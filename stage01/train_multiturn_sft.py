"""One-epoch incremental SimulSense LoRA SFT with inference-identical dialogue."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import autocast_context, resolve_device, set_local_device
from stage01.train_probe import load_wav_segment


TurnTargets = list[tuple[int, list[int]]]


def parse_turns(
    record: dict[str, Any], tokenizer: Any, stop_ids: Sequence[int], num_samples: int,
    *, chunk_samples: int = 16_000, max_new_tokens: int = 48,
) -> TurnTargets:
    """Check the declared 16 kHz audio schedule and unmodified incremental targets."""
    if type(chunk_samples) is not int or chunk_samples <= 0:
        raise ValueError("chunk_samples must be a positive integer")
    uid = record["id"]
    turns = record["turns"]
    ends = list(range(chunk_samples, num_samples, chunk_samples)) + [num_samples]
    if num_samples <= 0 or len(turns) != len(ends):
        raise ValueError(f"{uid}: invalid number of turns for {num_samples} samples")
    output = []
    texts = []
    forbidden = set(stop_ids) | set(getattr(tokenizer, "all_special_ids", ()))
    for index, (turn, end) in enumerate(zip(turns, ends)):
        if turn["end_sample"] != end:
            raise ValueError(f"{uid}: incorrect end_sample on turn {index}")
        if turn["turn_index"] != index or turn["is_final_turn"] is not (index == len(ends) - 1):
            raise ValueError(f"{uid}: invalid turn index or final marker on turn {index}")
        text = turn["target_text"]
        if not isinstance(text, str):
            raise ValueError(f"{uid}: expected text on turn {index}")
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) >= max_new_tokens:
            raise ValueError(f"{uid}: turn {index} cannot fit text plus EOS in decode cap {max_new_tokens}")
        if forbidden.intersection(token_ids):
            raise ValueError(f"{uid}: control token in translation on turn {index}")
        texts.append(text)
        output.append((end, token_ids))
    if not record["target_text"].strip() or "".join(texts) != record["target_text"]:
        raise ValueError(f"{uid}: incremental targets do not reconstruct the reference")
    return output


def build_teacher_forced_input(
    model: WhisperQwenSTModel, wav: np.ndarray, turns: TurnTargets, *, natural_end: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the committed prefix; gather only positions predicting target tokens and EOS."""
    with torch.no_grad():
        system = model._streaming_system_prompt_embeds("zh")
        user, assistant = model._streaming_user_audio_prompt_embeds("zh")
        close_ids = model.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        if not close_ids or close_ids[0] != model._im_end_id:
            raise RuntimeError("Unexpected SimulSense turn closure")
        final = (
            model._streaming_user_audio_prompt_embeds("zh", is_final_turn=True)
            if natural_end and model.explicit_end_of_speech else (user, assistant)
        )
    pieces = [system]
    positions, labels = [], []
    cursor, length = 0, system.shape[1]
    for index, (end, ids) in enumerate(turns):
        prefix, suffix = final if index == len(turns) - 1 else (user, assistant)
        _, speech = model.encode_speech_with_raw_states(wav[:end], end - cursor)
        if speech.shape[1] == 0:
            raise ValueError("Cannot supervise a turn with no acoustic frame")
        with torch.no_grad():
            text = model._encode_ids_embeds([*ids, *close_ids])
        pieces.extend((prefix, speech, suffix, text))
        start = length + prefix.shape[1] + speech.shape[1] + suffix.shape[1] - 1
        positions.extend(range(start, start + len(ids) + 1))
        labels.extend([*ids, model._im_end_id])
        length = start + 1 + len(ids) + len(close_ids)
        cursor = end
    return (
        torch.cat(pieces, dim=1),
        torch.tensor(positions, device=model.device, dtype=torch.long),
        torch.tensor(labels, device=model.device, dtype=torch.long),
    )


class MultiTurnLoRA(nn.Module):
    def __init__(self, backbone: WhisperQwenSTModel, *, rank: int, joint_adapter: bool = False) -> None:
        super().__init__()
        from peft import LoraConfig, get_peft_model

        self.backbone = backbone.eval().requires_grad_(False)
        targets = ["q_proj", "k_proj", "v_proj"]
        if joint_adapter:
            from proposed_modules.joint_sft_checkpoint import LORA_TARGETS

            targets = list(LORA_TARGETS)
        self.backbone.llm = get_peft_model(
            backbone.llm,
            LoraConfig(
                r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
                target_modules=targets, task_type="CAUSAL_LM",
            ),
        )
        backbone.speech_adapter.requires_grad_(joint_adapter)
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        expected = {
            name for name, _ in self.named_parameters()
            if ".lora_" in name or (joint_adapter and name.startswith("backbone.speech_adapter."))
        }
        if not any(".lora_" in name for name in trainable) or trainable != expected:
            raise RuntimeError(f"Unexpected SFT trainable parameters: {trainable ^ expected}")

    def forward_logits(
        self, wav: np.ndarray, turns: TurnTargets, *, natural_end: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, positions, labels = build_teacher_forced_input(self.backbone, wav, turns, natural_end=natural_end)
        with autocast_context(self.backbone.device, self.backbone.dtype):
            logits = self.backbone.llm(
                inputs_embeds=inputs, logits_to_keep=positions, use_cache=False, return_dict=True,
            ).logits
        return logits, labels

    def forward(self, wav: np.ndarray, turns: TurnTargets, natural_end: bool = False) -> torch.Tensor:
        logits, labels = self.forward_logits(wav, turns, natural_end=natural_end)
        return F.cross_entropy(logits.squeeze(0).float(), labels)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "output-dir", "whisper-path", "qwen-path", "simulsense-dir"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--expected-rows", type=int, default=4096)
    parser.add_argument("--chunk-samples", type=int, default=16_000,
                        help="Turn size in 16 kHz samples (15360 for the 960 ms trajectories)")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--whisper-padding-mask", action="store_true")
    parser.add_argument("--whisper-left-context-ms", type=int, default=-1)
    parser.add_argument("--whisper-do-normalize", action="store_true")
    parser.add_argument("--streaming-prompt-mode", choices=["standard", "new_speech_only"], default="standard")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    sys.modules.setdefault("bitsandbytes", None)
    if args.chunk_samples < 320 or args.chunk_samples % 16:
        parser.error("--chunk-samples must represent an integer number of milliseconds and be at least 20 ms")
    if min(args.expected_rows, args.max_new_tokens, args.rank, args.accumulation_steps) <= 0:
        parser.error("Expected rows, decode cap, LoRA rank and accumulation steps must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")

    manifest_hash = file_sha256(args.manifest)
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != args.expected_rows or len({row["id"] for row in records if row["id"]}) != len(records):
        raise ValueError("Training manifest coverage or ID uniqueness failed")

    if args.validate_only:
        import soundfile as sf
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.qwen_path), local_files_only=True)
        lengths = []
        for row in records:
            info = sf.info(row["wav_path"])
            start = round(float(row["offset_sec"]) * info.samplerate)
            count = round(float(row["duration_sec"]) * info.samplerate)
            if start < 0 or count <= 0 or start + count > info.frames:
                raise ValueError(f"{row['id']}: audio interval is outside source WAV")
            tokens = parse_turns(
                row, tokenizer, [tokenizer.eos_token_id], round(count * 16000 / info.samplerate),
                chunk_samples=args.chunk_samples, max_new_tokens=args.max_new_tokens,
            )
            lengths.extend(len(ids) for _, ids in tokens)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(args.output_dir / "target_preflight.json", {
            "manifest_sha256": manifest_hash, "rows": len(records), "turns": len(lengths),
            "empty_wait_turns": lengths.count(0), "max_text_tokens_per_turn": max(lengths),
            "max_new_tokens": args.max_new_tokens,
            "chunk_samples": args.chunk_samples,
        })
        print("MULTITURN_SFT_TARGET_PREFLIGHT_PASS", flush=True)
        return

    world = int(os.environ.get("WORLD_SIZE", "0"))
    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if world not in (1, 8) or rank != local_rank or not 0 <= rank < world:
        raise RuntimeError("Expected single-node torchrun with 1 (dry run) or 8 NPU ranks")
    if world == 1 and args.expected_rows == 4096:
        raise RuntimeError("Full 4096-row SFT requires eight NPU ranks")
    if resolve_device(f"npu:{local_rank}").type != "npu":
        raise RuntimeError("Training requires Ascend NPU; CPU fallback is forbidden")
    if len(records) % (world * args.accumulation_steps) != 0:
        raise ValueError("Manifest must partition evenly into whole optimizer steps without duplicates")
    device = set_local_device(local_rank)
    torch.manual_seed(args.seed)
    torch.distributed.init_process_group(backend="hccl")
    try:
        model_args = dict(
            whisper_path=str(args.whisper_path), qwen_path=str(args.qwen_path),
            simulsense_dir=str(args.simulsense_dir), device=device,
            streaming_prompt_mode=args.streaming_prompt_mode,
            whisper_padding_mask=args.whisper_padding_mask,
            whisper_left_context_ms=args.whisper_left_context_ms,
            whisper_do_normalize=args.whisper_do_normalize,
        )
        model = WhisperQwenSTModel.from_simulsense_dir(**model_args)
        trainer = MultiTurnLoRA(model, rank=args.rank)
        ddp = DistributedDataParallel(trainer, device_ids=[local_rank], broadcast_buffers=False)
        trainable = [param for param in ddp.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, fused=False, foreach=False)
        order = list(range(len(records)))
        random.Random(args.seed).shuffle(order)
        local_indices = order[rank::world]
        args.output_dir.mkdir(parents=True, exist_ok=True)
        step_loss, step, wait_turns, supervised_tokens = 0.0, 0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        with (args.output_dir / f"rank_{rank}.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
            for index, record_idx in enumerate(local_indices, start=1):
                row = records[record_idx]
                wav = load_wav_segment(row["wav_path"], offset_sec=row["offset_sec"], duration_sec=row["duration_sec"])
                turns = parse_turns(
                    row, model.tokenizer, model._stop_token_ids, len(wav),
                    chunk_samples=args.chunk_samples, max_new_tokens=args.max_new_tokens,
                )
                wait_turns += sum(not ids for _, ids in turns)
                supervised_tokens += sum(len(ids) + 1 for _, ids in turns)
                update = index % args.accumulation_steps == 0
                with nullcontext() if update else ddp.no_sync():
                    loss = ddp(wav, turns)
                    value = float(loss.detach().item())
                    if not math.isfinite(value):
                        raise RuntimeError(f"Nonfinite training loss on rank {rank} for {row['id']}")
                    (loss / args.accumulation_steps).backward()
                step_loss += value
                if update:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    print(f"SFT_STEP rank={rank} step={step} rows={index} loss={step_loss / args.accumulation_steps:.6f} grad_norm={grad_norm:.6f}", flush=True)
                    step_loss = 0.0
                ledger.write(json.dumps({"id": row["id"], "loss": value, "step": step}, allow_nan=False) + "\n")
        _write_json(args.output_dir / f"rank_{rank}.summary.json", {
            "rows": len(local_indices), "steps": step, "wait_turns": wait_turns,
            "supervised_tokens": supervised_tokens,
        })
        torch.distributed.barrier()
        if rank == 0:
            adapter = args.output_dir / "adapter"
            model.llm.save_pretrained(adapter, save_embedding_layers=False)
            weights = adapter / "adapter_model.safetensors"
            model_args.pop("device")
            _write_json(args.output_dir / "training_summary.json", {
                "epochs": 1, "rows": len(records), "optimizer_steps": step, "world_size": world,
                "manifest": str(args.manifest.resolve()), "manifest_sha256": manifest_hash,
                "model_args": model_args, "adapter_sha256": file_sha256(weights),
                "rank": args.rank, "learning_rate": args.learning_rate, "seed": args.seed,
                "accumulation_steps": args.accumulation_steps, "max_new_tokens": args.max_new_tokens,
                "chunk_samples": args.chunk_samples,
                "weights_only": True,
            })
            print("MULTITURN_SFT_EPOCH_COMPLETE", flush=True)
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

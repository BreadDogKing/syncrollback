"""Matched 910B continuation with current-turn recovery as the sole treatment."""

from __future__ import annotations

import argparse
from itertools import islice
import json
import math
import os
from pathlib import Path
import socket
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import autocast_context, set_local_device
from proposed_modules.joint_sft_checkpoint import PROTOCOL, save_joint_sft_checkpoint, sha256
from stage01.recovery_sft_objective import current_recovery_loss, load_recovery_pair, recovery_weights
from stage01.train_multiturn_sft import build_teacher_forced_input, _write_json
from stage01.train_sft_v2 import ACCUM, EXCLUDED_NODE, SEED, WORLD, _audio, _order, _read_rows, _touched_groups


UPDATES = 32
WARMUP = 4
PEAK_LR = 1e-5


def _lr(step: int) -> float:
    if step <= WARMUP:
        return PEAK_LR * step / WARMUP
    phase = (step - WARMUP) / (UPDATES - WARMUP)
    return PEAK_LR * (1 + math.cos(math.pi * phase)) / 2


class RecoveryTrainer(nn.Module):
    def __init__(self, model: WhisperQwenSTModel) -> None:
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.groups = {"speech_adapter": [], "lora": []}
        for name, param in self.model.named_parameters():
            group = "speech_adapter" if name.startswith("speech_adapter.") else "lora" if ".lora_" in name else None
            if group is not None:
                param.requires_grad_(True)
                self.groups[group].append((name, param))
        if not all(self.groups.values()):
            raise ValueError("Expected an already loaded joint LoRA and speech_adapter checkpoint")

    def forward(self, wav, turns, natural_end: bool, *, auxiliary: bool = False):
        if auxiliary:
            if natural_end:
                raise ValueError("Recovery training never injects a real-final prompt")
            return current_recovery_loss(self.model, wav, turns)
        inputs, positions, labels = build_teacher_forced_input(self.model, wav, turns, natural_end=natural_end)
        with autocast_context(self.model.device, self.model.dtype):
            logits = self.model.llm(inputs_embeds=inputs, logits_to_keep=positions,
                                    use_cache=False, return_dict=True).logits
        return F.cross_entropy(logits.squeeze(0).float(), labels), labels.numel()


def _load_data(args) -> tuple[list[dict], list[dict], str, str]:
    rows = _read_rows(args.manifest, 8000)
    data_sha = sha256(args.manifest)
    anchor = json.loads((args.anchor / "checkpoint.json").read_text())
    if anchor["train_manifest_sha256"] != data_sha or anchor["optimizer_step"] != 1000:
        raise ValueError("Primary trajectories must match the initial checkpoint training cohort")
    pair_sha = sha256(args.pairs)
    audit = json.loads(args.pair_audit.read_text())
    if (pair_sha != audit["observed_source_sha256"] or audit["confirm50_opened"] is not False
            or audit["overlap_excluded_talks"] != 0 or audit["verification"] != {"verified_pcm_and_history": WORLD * UPDATES}):
        raise ValueError("Paired supervision is not from the verified frozen cohort")
    pairs = [json.loads(line) for line in args.pairs.read_text().splitlines()]
    heldout = [json.loads(line) for line in args.mechanism_eval.read_text().splitlines()]
    if len(heldout) != 21 or len({row["talk_id"] for row in heldout}) != 21:
        raise ValueError("Expected the 21-talk mechanism cohort")
    old = {row["id"]: row for row in rows}
    if len(pairs) != WORLD * UPDATES or len({row["talk_id"] for row in pairs}) != len(pairs):
        raise ValueError("Expected a single pair per training talk")
    if {row["talk_id"] for row in heldout} & {Path(row["wav_path"]).stem for row in rows}:
        raise ValueError("Mechanism evaluation talks overlap primary training")
    for pair in pairs:
        row = old[pair["id"]]
        index = pair["current_turn_index"]
        prefix = row["turns"][:index + 1]
        if (Path(row["wav_path"]).stem != pair["talk_id"] or row["wav_path"] != pair["wav_path"]
                or round(row["offset_sec"] * 16000) != pair["start_sample"] or len(row["turns"]) <= index + 1
                or prefix[-1]["end_sample"] != pair["cutoff_samples"]
                or [turn["target_text"] for turn in prefix] != [*pair["complete_history"], ""]):
            raise ValueError(f"Paired prefix differs from original trajectory: {pair['id']}")
    return rows, pairs, data_sha, pair_sha


def _backward(ddp, wav, turns, natural_end, coefficient, *, auxiliary=False):
    loss, count = ddp(wav, turns, natural_end, auxiliary=auxiliary)
    value = float(loss.detach())
    if not math.isfinite(value):
        raise RuntimeError("Nonfinite recovery training loss")
    (coefficient * loss).backward()
    return {"ce": value, "labels": count, "coefficient": coefficient}


def _train(args, model, rows, pairs, data_sha, pair_sha, rank):
    trainer = RecoveryTrainer(model)
    ddp = DistributedDataParallel(trainer, device_ids=[rank], broadcast_buffers=False)
    params = [param for param in trainer.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=PEAK_LR, fused=False, foreach=False)
    named = dict(model.named_parameters())
    before = {name: param.detach().cpu().clone() for name, param in named.items() if param.requires_grad}
    frozen = {name: param._version for name, param in named.items() if not param.requires_grad}
    covered_weight, withheld_weight = recovery_weights(enabled=args.arm == "recovery")
    order = _order(rows, rank)
    args.output_dir.mkdir(exist_ok=True)
    path = args.output_dir / f"rank_{rank}.jsonl"
    with path.open("x", encoding="utf-8", buffering=1) as ledger:
        for step in range(1, UPDATES + 1):
            optimizer.zero_grad(set_to_none=True)
            primary = []
            for _, row in islice(order, ACCUM):
                wav, turns = _audio(row, model)
                with ddp.no_sync():
                    stat = _backward(ddp, wav, turns, row["natural_end"], 1 / ACCUM)
                primary.append({"id": row["id"], **stat})
            pair = pairs[(step - 1) * WORLD + rank]
            wav, full, missing = load_recovery_pair(pair, model)
            with ddp.no_sync():
                covered = _backward(ddp, wav, full, False, covered_weight, auxiliary=True)
            withheld = _backward(ddp, wav, missing, False, withheld_weight, auxiliary=True)
            entry = {"step": step, "primary": primary, "pair_id": pair["id"], "covered": covered, "withheld": withheld}
            if step == 1:
                entry["gradients"] = _touched_groups(trainer.groups, None)
            entry["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            entry["learning_rate"] = _lr(step)
            for group in optimizer.param_groups:
                group["lr"] = entry["learning_rate"]
            optimizer.step()
            if step == 1:
                entry["updates"] = _touched_groups(trainer.groups, before)
                if any(named[name].grad is not None or named[name]._version != version for name, version in frozen.items()):
                    raise RuntimeError("Frozen Whisper or base parameters changed")
                entry["frozen_unchanged"] = True
                before.clear()
            ledger.write(json.dumps(entry, allow_nan=False) + "\n")
            print(f"RECOVERY_SFT_STEP arm={args.arm} rank={rank} step={step} grad_norm={entry['grad_norm']:.6f}", flush=True)
    torch.distributed.barrier()
    if rank == 0:
        checkpoint = args.output_dir / f"step_{UPDATES}"
        save_joint_sft_checkpoint(model, checkpoint, step=UPDATES, manifest_sha256=data_sha)
        _write_json(args.output_dir / "training_summary.json", {
            "arm": args.arm, "optimizer_steps_after_anchor": UPDATES, "world_size": WORLD,
            "global_batch": WORLD * ACCUM, "seed": SEED, "pair_rows": len(pairs),
            "peak_learning_rate": PEAK_LR, "warmup_steps": WARMUP, "schedule": "linear_warmup_cosine",
            "manifest_sha256": data_sha, "pair_sha256": pair_sha, "checkpoint_sha256": sha256(checkpoint / "checkpoint.json"),
            "initial_checkpoint_sha256": sha256(args.anchor / "checkpoint.json"), "initial_optimizer_step": 1000,
            "auxiliary_coefficients": {"covered": covered_weight, "withheld": withheld_weight}, "confirm50_opened": False,
        })
    torch.distributed.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("validate", "control", "recovery"))
    for name in ("manifest", "pairs", "pair-audit", "mechanism-eval", "anchor"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("whisper-path", "qwen-path", "simulsense-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    sys.modules.setdefault("bitsandbytes", None)
    rows, pairs, data_sha, pair_sha = _load_data(args)
    if args.arm == "validate":
        print("RECOVERY_SFT_INPUTS_VALID", len(rows), len(pairs), data_sha, pair_sha)
        return
    hostname = socket.gethostname().split(".", 1)[0]
    rank = int(os.environ.get("RANK", -1))
    if (hostname == EXCLUDED_NODE or int(os.environ.get("WORLD_SIZE", 0)) != WORLD
            or not 0 <= rank < WORLD or rank != int(os.environ.get("LOCAL_RANK", -1))):
        raise RuntimeError("Recovery training requires one eligible 8-NPU node")
    device = set_local_device(rank)
    if device.type != "npu":
        raise RuntimeError("NPU required for recovery training")
    torch.manual_seed(SEED)
    torch.distributed.init_process_group(backend="hccl")
    try:
        model = WhisperQwenSTModel.from_simulsense_dir(
            **PROTOCOL, device=device, whisper_path=str(args.whisper_path), qwen_path=str(args.qwen_path),
            simulsense_dir=str(args.simulsense_dir), joint_sft_checkpoint=str(args.anchor),
        )
        _train(args, model, rows, pairs, data_sha, pair_sha, rank)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

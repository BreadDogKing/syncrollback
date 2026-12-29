"""Run the fixed single-node 960 ms joint SFT experiment or its exact reload gate."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import socket
import sys

import torch
from torch.nn.parallel import DistributedDataParallel

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import set_local_device
from proposed_modules.joint_sft_checkpoint import PROTOCOL, save_joint_sft_checkpoint, sha256
from stage01.run_stage1_streaming import stream_single_utterance
from stage01.train_multiturn_sft import MultiTurnLoRA, build_teacher_forced_input, parse_turns, _write_json
from stage01.train_probe import load_wav_segment
from stage01.gradient_audit import changes, inspect_gradients


CHUNK = 15360
NEW_TOKENS = 48
WORLD = 8
ACCUM = 4
SAVE_STEPS = (64, 128, 250, 500, 1000)
LR = 3e-5
WARMUP = 50
SEED = 20261211
EXCLUDED_NODE = "review-npu-node"


def _read_rows(path: Path, expected: int) -> list[dict]:
    with path.open(encoding="utf-8", newline="\n") as handle:
        rows = [json.loads(line) for line in handle]
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise ValueError(f"Expected {expected} unique training rows in {path}")
    if any(type(row["natural_end"]) is not bool for row in rows):
        raise ValueError("Every row needs an explicit natural_end boolean")
    return rows


def _audio(row: dict, model: WhisperQwenSTModel):
    wav = load_wav_segment(row["wav_path"], offset_sec=row["offset_sec"], duration_sec=row["duration_sec"])
    turns = parse_turns(row, model.tokenizer, model._stop_token_ids, len(wav),
                        chunk_samples=CHUNK, max_new_tokens=NEW_TOKENS)
    return wav, turns


def _short_multiturn(rows: list[dict]) -> dict:
    for row in rows:
        turns = row["turns"]
        if row["natural_end"] and len(turns) > 1:
            tail = turns[-1]["end_sample"] - turns[-2]["end_sample"]
            if 0 < tail < CHUNK and max(1, round(tail / 320)) < 48:
                return row
    raise ValueError("Smoke requires a true short tail with a preceding non-final turn")


@torch.inference_mode()
def _snapshot(model: WhisperQwenSTModel, row: dict) -> dict:
    from proposed_modules.device_compat import autocast_context

    wav, turns = _audio(row, model)
    inputs, positions, labels = build_teacher_forced_input(model, wav, turns, natural_end=row["natural_end"])
    with autocast_context(model.device, model.dtype):
        logits = model.llm(inputs_embeds=inputs, logits_to_keep=positions, use_cache=False, return_dict=True).logits
    replay = []

    def capture(_module, _args, kwargs, output):
        replay.append((kwargs["inputs_embeds"].cpu().clone(), output.logits[:, -1, :].cpu().clone()))

    handle = model.llm.register_forward_hook(capture, with_kwargs=True)
    try:
        instance, audits = stream_single_utterance(
            model, wav, utt_id=row["id"], tgt_lang="zh", policy="no_retain", chunk_ms=960,
            max_new_tokens=NEW_TOKENS, enable_external_tail_truncation=False,
        )
    finally:
        handle.remove()
    if [audit["end_of_speech_prompt"] for audit in audits] != [False] * (len(turns) - 1) + [True]:
        raise RuntimeError("Incremental EOS prompt did not follow the real waveform end")
    return {
        "teacher": [inputs.cpu(), positions.cpu(), labels.cpu(), logits.cpu()],
        "replay": replay,
        "prediction": instance["prediction"],
        "actions": [{key: audit[key] for key in ("accepted_text", "accepted_tokens", "stop_reason", "end_of_speech_prompt")}
                    for audit in audits],
    }


def _require_exact(expected, actual, where: str = "snapshot") -> None:
    if torch.is_tensor(expected):
        if expected.dtype != actual.dtype or not torch.equal(expected, actual):
            raise RuntimeError(f"Exact checkpoint reload failed at {where}")
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise RuntimeError(f"Snapshot keys differ at {where}")
        for key in expected:
            _require_exact(expected[key], actual[key], f"{where}.{key}")
    elif isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            raise RuntimeError(f"Snapshot lengths differ at {where}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            _require_exact(left, right, f"{where}[{index}]")
    elif expected != actual:
        raise RuntimeError(f"Snapshot values differ at {where}")


def _order(rows: list[dict], rank: int):
    epoch = 0
    while True:
        indices = list(range(len(rows)))
        random.Random(SEED + epoch).shuffle(indices)
        yield from ((epoch, rows[index]) for index in indices[rank::WORLD])
        epoch += 1


def _lr(step: int, end: int = SAVE_STEPS[-1]) -> float:
    if step <= WARMUP:
        return LR * step / WARMUP
    return LR * (1 + math.cos(math.pi * (step - WARMUP) / (end - WARMUP))) / 2


def _touched_groups(parameters: dict, before: dict | None) -> dict:
    stats = {}
    for group, members in parameters.items():
        if before is None:
            norms = torch.stack([param.grad.detach().float().norm() for _, param in members if param.grad is not None])
            if len(norms) != len(members) or not bool(torch.isfinite(norms).all()) or float(norms.max()) <= 0:
                raise RuntimeError(f"No finite nonzero gradient for {group}")
            stats[group] = {"max_parameter_grad_l2": float(norms.max())}
        else:
            count = sum(not torch.equal(param.detach().cpu(), before[name]) for name, param in members)
            if count == 0:
                raise RuntimeError(f"Optimizer step did not update {group}")
            stats[group] = {"changed_tensors": count, "total_tensors": len(members)}
    return stats


@contextmanager
def _layer_counter(decoder):
    calls = []
    handle = None
    if decoder is not None:
        def count_layer(_module, _args):
            calls.append(1)

        handle = decoder.layers[0].register_forward_pre_hook(count_layer)
    try:
        yield calls
    finally:
        if handle is not None:
            handle.remove()


def paired_trainer(model):
    from stage01.paired_preflight import check_initial
    from stage01.retain_sft import RetainLoRA

    torch.manual_seed(SEED)
    trainer = RetainLoRA(model, rank=16, joint_adapter=True)
    check_initial(model)
    if not model.llm.get_base_model().model.recompute_retain_layers:
        raise RuntimeError("Fixed schedules require decoder recomputation")
    return trainer


def _check_frozen(named, frozen):
    for name, (original, version) in frozen.items():
        current = named[name]
        if (current is not original or current.requires_grad or current.grad is not None
                or current._version != version):
            raise RuntimeError(f"Frozen parameter changed or obtained gradient: {name}")


def _write_entry(ledger, entry, paired, device, runtime=None):
    groups = entry.get("gradient_groups", {})
    stop = any(g["persistent_zero_gradient"] or g["persistent_no_change"] for g in groups.values())
    if stop:
        entry["halt"] = "GRADIENT_GROUP_REVIEW"
    def persist():
        ledger.write(json.dumps(entry, allow_nan=False) + "\n")
        if paired and entry["step"] in (2, 64, 128, 250, 500) and (groups or "learning_rate" in entry):
            ledger.flush()
            os.fsync(ledger.fileno())

    if runtime is not None:
        runtime.phase(persist)
    else:
        persist()
    if paired and entry["step"] == 2 and groups:
        # No rank may start step 3 until all eight ledgers are durable.
        flag = torch.tensor([int(stop)], device=device, dtype=torch.int32)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        if flag.item():
            raise RuntimeError("GRADIENT_GROUP_REVIEW: step 2 recorded, stopping before step 3")


def _backward(loss, runtime, update):
    if runtime is not None and update:
        # All ranks vote before entering DDP. No conditional guards inside its reduction.
        runtime.phase(lambda: None)
    if runtime is not None and not update:
        runtime.phase(lambda: (loss / ACCUM).backward())
    else:
        (loss / ACCUM).backward()


def _train(args, model_args: dict, rows: list[dict], dataset_sha: str, rank: int) -> None:
    continuous = args.mode == "open500"
    ddp_check = args.mode == "ddp_smoke18"
    smoke = args.mode == "smoke" or ddp_check
    if ddp_check:
        from stage01.fixed18_ddp_smoke import capture, gradient_digest, smoke_batch, select_controls
        from stage01.verify_fixed18 import _digest

        select_controls(smoke_batch(rows))
    plans = None
    trainer_type = MultiTurnLoRA
    if args.retain_plan:
        from stage01.retain_schedule import load_plans
        from stage01.retain_sft import RetainLoRA

        plans = load_plans(args.retain_plan, rows, mode=args.retain_plan_mode)
        trainer_type = RetainLoRA
    paired = args.retain_plan_mode in ("fixed0", "fixed18")
    cosine_end = 500 if paired else SAVE_STEPS[-1]
    if paired:
        from stage01.paired_preflight import CONTROL, PLANS, STEP0
        if dataset_sha != CONTROL or sha256(args.retain_plan) != PLANS[args.retain_plan_mode]:
            raise ValueError("Unpinned paired input")
    gate = None
    if paired and not smoke and not continuous:
        from stage01.paired_safety import MILESTONES, PairedGate
        if not set(MILESTONES).issubset(SAVE_STEPS):
            raise RuntimeError("Missing mandatory paired checkpoint")
        gate = PairedGate(args.paired_dir, args.launch_sha, args.retain_plan_mode, args.output_dir, rank)
    max_steps = 1 if smoke else (500 if plans else SAVE_STEPS[-1])
    model = WhisperQwenSTModel.from_simulsense_dir(**model_args)
    trainer = paired_trainer(model) if paired else trainer_type(model, rank=16, joint_adapter=True)
    if continuous:
        trainer.open_empty = args.open_empty
        trainer.max_open_empty_turns = args.max_open_empty_turns
        from stage01.open_training import locked_visits, ready
        from stage01.retain_sft import audio_digest
        from stage01.paired_runtime import verify_visit
        expected = locked_visits(rows, rank, args.order, plans, _lr)
        print(f"INITIAL_AND_ORDER_OK rank={rank} open={args.open_empty}", flush=True)
    ddp = DistributedDataParallel(trainer, device_ids=[rank], broadcast_buffers=False)
    decoder = None
    if ddp_check:
        decoder = model.llm.get_base_model().model
        if not decoder.recompute_retain_layers or torch.distributed.get_backend() != "hccl":
            raise RuntimeError("Expected HCCL and decoder recomputation")
    named = dict(trainer.named_parameters())
    trainable = [param for param in named.values() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, fused=False, foreach=False)
    optimizer.zero_grad(set_to_none=True)
    if smoke and not paired:
        groups = {
            "speech_adapter": [(name, param) for name, param in named.items() if name.startswith("backbone.speech_adapter.")],
            "lora": [(name, param) for name, param in named.items() if ".lora_" in name],
        }
        before = {name: param.detach().cpu().clone() for name, param in named.items() if param.requires_grad}
    if smoke or paired:
        frozen = {name: (param, param._version) for name, param in named.items() if not param.requires_grad}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if gate is not None:
        from stage01.paired_runtime import Residency, expected_visits, reconcile_order, verify_visit
        from stage01.retain_sft import audio_digest
        expected = iter(expected_visits(rows, rank))
        gate.verify_prefix = lambda step: reconcile_order(gate.root, rows, plans, _order, _lr, steps=step)
        gate.runtime = Residency(gate, args.paired_store, model_args["device"])
        gate.runtime.start()
    previous = {}
    path = args.output_dir / f"rank_{rank}.jsonl"
    with _layer_counter(decoder) as calls, path.open("x", encoding="utf-8", buffering=1) as ledger:
        for index, (epoch, row) in enumerate(islice(_order(rows, rank), max_steps * ACCUM), 1):
            step = (index + ACCUM - 1) // ACCUM
            visit = {}
            if gate is not None or continuous:
                def load_visit():
                    wav, turns = _audio(row, model)
                    proof = verify_visit(epoch, row, next(expected), plans[row["id"]],
                                         audio_digest(wav), args.retain_plan_mode)
                    return wav, turns, proof
                wav, turns, visit = gate.runtime.phase(load_visit) if gate else load_visit()
            else:
                wav, turns = _audio(row, model)
            update = index % ACCUM == 0
            if ddp_check:
                calls.clear()
            with nullcontext() if update else ddp.no_sync():
                sync = ddp.require_backward_grad_sync
                extra = (plans[row["id"]],) if plans else ()
                def forward():
                    loss = ddp(wav, turns, row["natural_end"], *extra)
                    value = float(loss.detach())
                    if not math.isfinite(value):
                        raise RuntimeError(f"Nonfinite loss at step {step}, rank {rank}, sample {row['id']}")
                    return loss, value

                loss, value = gate.runtime.phase(forward) if gate else forward()
                _backward(loss, gate.runtime if gate else None, update)
            def prepare_update():
                entry = {"id": row["id"], "step": step, "epoch": epoch, "loss": value, "microbatch": index, **visit}
                if ddp_check:
                    if sync != update or len(calls) < 2:
                        raise RuntimeError("DDP sync or activation recomputation mismatch")
                    entry.update(sync=sync, layer_calls=len(calls), backend=str(torch.distributed.get_backend()),
                                 fixed=plans[row["id"]]["fixed"], natural_end=row["natural_end"],
                                 samples=len(wav), turn_count=len(turns))
                    if index >= ACCUM - 1:
                        entry["grad_sha"] = gradient_digest(named)
                if plans:
                    entry["policy"] = plans[row["id"]]["policy"]
                    entry["tokens"] = sum(len(ids) + 1 for _, ids in turns)
                    entry["peak_bytes"] = torch.npu.max_memory_allocated()
                if update:
                    if smoke and not paired:
                        entry["gradients"] = _touched_groups(groups, None)
                    diagnostics = inspect_gradients(named, step <= 2) if paired else None
                    entry["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
                    entry["learning_rate"] = LR if args.mode == "smoke" else _lr(step, cosine_end)
                    for group in optimizer.param_groups:
                        group["lr"] = entry["learning_rate"]
                    if smoke or paired:
                        _check_frozen(dict(trainer.named_parameters()), frozen)
                return entry, diagnostics if update else None

            entry, diagnostics = gate.runtime.phase(prepare_update) if gate else prepare_update()

            def apply_update():
                nonlocal previous, diagnostics
                optimizer.step()
                if diagnostics is not None:
                    previous = changes(named, diagnostics, step, entry["learning_rate"],
                                       optimizer.param_groups[0]["weight_decay"], previous)
                    entry["gradient_groups"] = previous
                    diagnostics = None
                if smoke and not paired:
                    entry["updates"] = _touched_groups(groups, before)
                if smoke or paired:
                    _check_frozen(dict(trainer.named_parameters()), frozen)
                    entry["no_frozen_grad_or_update"] = True
                if ddp_check:
                    entry["updated_sha"] = _digest((n, p) for n, p in named.items() if p.requires_grad)["sha256"]
                optimizer.zero_grad(set_to_none=True)
                print(f"SFT_V2_STEP rank={rank} step={step} rows={index} loss={value:.6f}", flush=True)

            if update:
                if gate:
                    gate.runtime.phase(apply_update)
                else:
                    apply_update()
            _write_entry(ledger, entry, paired, model_args["device"], gate.runtime if gate else None)
            if update and (smoke or step in SAVE_STEPS):
                torch.distributed.barrier()

                def save_step():
                    if rank != 0:
                        return
                    save_joint_sft_checkpoint(model, args.output_dir / f"step_{step}", step=step,
                                              manifest_sha256=dataset_sha)
                    if continuous:
                        ready(args, model, step)
                    if ddp_check:
                        _write_json(args.output_dir / "pre_reload18.json", capture(model, smoke_batch(rows), plans))
                    elif smoke:
                        torch.save(_snapshot(model.eval(), _short_multiturn(rows)), args.output_dir / "pre_reload.pt")
                if gate is not None:
                    gate.runtime.phase(save_step)
                else:
                    save_step()
                torch.distributed.barrier()
                if gate is not None and step in MILESTONES:
                    print(f"PAIRED_WAIT rank={rank} step={step}", flush=True)
                    digest = gate.wait(step)
                    torch.distributed.barrier()
                    print(f"PAIRED_PASS rank={rank} step={step} sha={digest}", flush=True)
    def write_summary():
        if rank != 0:
            return
        _write_json(args.output_dir / "training_summary.json", {
            "mode": args.mode, "hostname": socket.gethostname(), "optimizer_steps": max_steps,
            "rows": len(rows), "world_size": WORLD, "global_batch": WORLD * ACCUM,
            "saved_steps": [1] if smoke else [s for s in SAVE_STEPS if s <= max_steps], "seed": SEED,
            **({"retain_plan_sha256": sha256(args.retain_plan), "retain_plan_mode": args.retain_plan_mode,
                "cosine_end": cosine_end,
                "recompute_layers": True} if plans else {}),
            **(dict(open_empty=args.open_empty, max_open_empty_turns=args.max_open_empty_turns,
                    order_sha256=sha256(args.order)) if continuous else {}),
            **({"step0_checkpoint_sha256": STEP0} if paired else {}),
            "manifest": str(args.manifest.resolve()), "manifest_sha256": dataset_sha,
            "model_args": {key: str(value) if key == "device" else value for key, value in model_args.items()},
            "lora_rank": 16, "lora_alpha": 32, "max_new_tokens": NEW_TOKENS, "chunk_samples": CHUNK,
            "peak_learning_rate": LR, "warmup_steps": None if args.mode == "smoke" else WARMUP,
            "schedule": "constant_smoke" if args.mode == "smoke" else "linear_warmup_cosine",
        })
    if gate is not None:
        gate.runtime.phase(write_summary)
        gate.runtime.finish(lambda: reconcile_order(gate.root, rows, plans, _order, _lr))
    else:
        torch.distributed.barrier()
        write_summary()
        torch.distributed.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    checks = ("verify18", "init18", "reload18")
    ddp_checks = ("ddp_smoke18", "ddp_reload18")
    parser.add_argument("mode", choices=("smoke", "reload", "train", "open500", *checks, *ddp_checks))
    for key in ("manifest", "output-dir", "whisper-path", "qwen-path", "simulsense-dir"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--retain-plan", type=Path)
    parser.add_argument("--paired-dir", type=Path, help="Shared, fresh two-arm safety directory")
    parser.add_argument("--launch-sha", help="Externally locked launch.json SHA-256")
    parser.add_argument("--step0", type=Path, help="Pinned archived common initialization for paired training")
    parser.add_argument("--retain-plan-mode", choices=("mixed", "fixed0", "fixed18"), default="mixed")
    parser.add_argument("--open-empty", action="store_true")
    parser.add_argument("--max-open-empty-turns", type=int, default=8)
    parser.add_argument("--order", type=Path)
    parser.add_argument("--closed-reference", type=Path)
    args = parser.parse_args()
    if args.mode == "open500":
        if (args.retain_plan_mode == "mixed" or not args.order or args.max_open_empty_turns != 8
                or args.paired_dir or args.launch_sha or (args.open_empty and args.closed_reference)):
            parser.error("open500 needs a fixed schedule, order, limit 8 and an independent run")
        if args.output_dir.exists() and any(args.output_dir.glob("step_*")):
            parser.error("open500 refuses a populated output directory")
    elif args.open_empty or args.order or args.closed_reference:
        parser.error("Open-Empty training options require open500")
    if (args.mode in (*checks, *ddp_checks) or args.retain_plan_mode != "mixed") and not args.retain_plan:
        parser.error("Fixed schedules require --retain-plan")
    if args.mode in ("train", "open500") and args.retain_plan_mode in ("fixed0", "fixed18"):
        from stage01.paired_preflight import STEP0
        if args.mode == "train" and (not args.paired_dir or not args.launch_sha):
            parser.error("Paired training requires --paired-dir and --launch-sha")
        if args.step0 is None or sha256(args.step0 / "checkpoint.json") != STEP0:
            parser.error("Paired training requires the pinned --step0 checkpoint directory")
        init = json.loads((args.step0 / "checkpoint.json").read_text())
        for name, digest in init["files_sha256"].items():
            if sha256(args.step0 / name) != digest:
                parser.error("Step_0 tensor file mismatch")
    if args.mode in (*checks, *ddp_checks) and args.retain_plan_mode != "fixed18":
        parser.error("R=18 verification requires --retain-plan-mode fixed18")
    if args.retain_plan and args.mode in ("smoke", "reload"):
        parser.error("Use verify18 and reload18 to check a fixed18 plan")
    sys.modules.setdefault("bitsandbytes", None)
    if socket.gethostname().split(".", 1)[0] == EXCLUDED_NODE:
        raise RuntimeError(f"Refusing execution on {EXCLUDED_NODE}")
    dataset_sha = sha256(args.manifest)
    model_args = {**PROTOCOL, **{key: str(getattr(args, key))
                                for key in ("whisper_path", "qwen_path", "simulsense_dir")}}
    if args.mode in checks:
        from stage01.verify_fixed18 import verify

        verify(args, model_args, dataset_sha)
        return
    rows = _read_rows(args.manifest, 8000 if args.mode in ("train", "open500", *ddp_checks) else 32)
    if args.mode == "ddp_reload18":
        from stage01.fixed18_ddp_smoke import replay

        replay(args, model_args, rows, dataset_sha, WORLD, ACCUM, _lr(1))
        return
    if args.mode == "reload":
        summary = json.loads((args.output_dir / "training_summary.json").read_text(encoding="utf-8"))
        if summary["manifest_sha256"] != dataset_sha or summary["optimizer_steps"] != 1:
            raise RuntimeError("Smoke provenance mismatch")
        checkpoint = args.output_dir / "step_1"
        model = WhisperQwenSTModel.from_simulsense_dir(
            **model_args, device=set_local_device(0), joint_sft_checkpoint=str(checkpoint),
        )
        expected = torch.load(args.output_dir / "pre_reload.pt", map_location="cpu", weights_only=True)
        _require_exact(expected, _snapshot(model, _short_multiturn(rows)))
        _write_json(args.output_dir / "reload_pass.json", {
            "teacher_and_incremental_exact": True, "checkpoint_sha256": sha256(checkpoint / "checkpoint.json"),
            "manifest_sha256": dataset_sha, "sample_id": _short_multiturn(rows)["id"],
        })
        print("SFT_V2_RELOAD_EXACT_PASS", flush=True)
        return

    rank = int(os.environ.get("RANK", "-1"))
    if int(os.environ.get("WORLD_SIZE", "0")) != WORLD or rank != int(os.environ.get("LOCAL_RANK", "-1")) or not 0 <= rank < WORLD:
        raise RuntimeError("Expected one torchrun node with eight ranks")
    paired = args.mode == "train" and args.retain_plan_mode in ("fixed0", "fixed18")
    from stage01.paired_common import supervised
    guard = supervised(args.paired_dir, f"{args.retain_plan_mode}.{rank}", lambda: dict(mode="train")) if paired else nullcontext()
    with guard:
        _distributed_train(args, model_args, rows, dataset_sha, rank, paired)


def _distributed_train(args, model_args, rows, dataset_sha, rank, paired):
    device = set_local_device(rank)
    if device.type != "npu":
        raise RuntimeError("NPU is required; CPU fallback forbidden")
    torch.manual_seed(SEED)
    try:
        if paired:
            from datetime import timedelta
            timeout = timedelta(seconds=600)
            rendezvous = torch.distributed.rendezvous("env://", timeout=timeout)
            store, rid, size = next(rendezvous)
            store.set_timeout(timeout)
            args.paired_store = store
            torch.distributed.init_process_group(backend="hccl", store=store, rank=rid,
                                                 world_size=size, timeout=timeout)
        else:
            torch.distributed.init_process_group(backend="hccl")
        _train(args, {**model_args, "device": device}, rows, dataset_sha, rank)
    except BaseException:
        if paired:
            from stage01.paired_safety import publish
            try:
                publish(args.paired_dir/"ABORT", dict(arm=args.retain_plan_mode, rank=rank))
            except FileExistsError:
                pass
        raise
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

"""Evidence for a single production-schedule fixed18 optimizer update."""
from __future__ import annotations

import json
from itertools import groupby, islice
from pathlib import Path

import torch

from proposed_modules.device_compat import set_local_device
from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.joint_sft_checkpoint import sha256
from stage01.retain_schedule import load_plans
from stage01.retain_sft import audio_digest, encode_turns, build_tree, tree_logits
from stage01.train_multiturn_sft import _write_json
from stage01.verify_fixed18 import _digest, _fingerprints, _free, _check_positions
from stage01.train_sft_v2 import ACCUM, WORLD, _audio, _order, _require_exact


def smoke_batch(rows):
    streams = [islice(_order(rows, rank), ACCUM) for rank in range(WORLD)]
    return [row for step in zip(*streams, strict=True) for _, row in step]


def select_controls(rows):
    """Use real long context with a blank run, plus the opposite endpoint type."""
    def eligible(row):
        return (row["turns"][-1]["end_sample"] > 18 * 16000 and
                any(blank and len(list(run)) >= 2 for blank, run in
                    groupby(row["turns"], lambda t: t["target_text"] == "")))

    long = next((r for r in rows if r["natural_end"] and eligible(r)), None)
    if long is None:
        raise ValueError("Missing long recording with consecutive empty turns")
    other = min((r for r in rows if r["natural_end"] != long["natural_end"] and len(r["turns"]) >= 3),
                key=lambda r: len(r["turns"]), default=None)
    if other is None:
        raise ValueError("Need both natural and cropped recordings")
    return [long, other]


def gradient_digest(named):
    items = [(n, p.grad) for n, p in named.items() if p.requires_grad]
    if any(g is None for _, g in items):
        raise RuntimeError("Missing trainable gradient")
    return _digest(items)["sha256"]


def check_ranks(output_dir: Path, world: int, accum: int, expected_lr: float, manifest):
    if (world, accum) != (WORLD, ACCUM) or len(manifest) < world * accum:
        raise ValueError("Expected the production batch layout")
    batch = smoke_batch(manifest)
    if set(output_dir.glob("rank_*.jsonl")) != {output_dir / f"rank_{i}.jsonl" for i in range(world)}:
        raise RuntimeError("Missing or unexpected rank ledger")
    records = []
    for rank in range(world):
        rows = list(map(json.loads, (output_dir / f"rank_{rank}.jsonl").read_text().splitlines()))
        if len(rows) != accum:
            raise RuntimeError("Wrong accumulation count")
        for i, row in enumerate(rows):
            if row["id"] != batch[i * world + rank]["id"] or row["epoch"] != 0:
                raise RuntimeError(f"Wrong sample order at rank {rank}, microbatch {i + 1}")
            if (row["sync"] != (i == accum - 1) or row["layer_calls"] < 2 or row["backend"] != "hccl"
                    or row["step"] != 1 or row["microbatch"] != i + 1 or row["fixed"] != 18):
                raise RuntimeError("Missing fixed18, HCCL, recomputation or no_sync evidence")
        if rows[-1]["learning_rate"] != expected_lr:
            raise RuntimeError("Warmup drift")
        records.append(rows)
    if len({r["id"] for rows in records for r in rows}) != world * accum:
        raise RuntimeError("Repeated DDP input")
    local = {rows[-2]["grad_sha"] for rows in records}
    reduced = {rows[-1]["grad_sha"] for rows in records}
    weights = {rows[-1]["updated_sha"] for rows in records}
    if len(local) < 2 or len(reduced) != 1 or len(weights) != 1:
        raise RuntimeError("Gradient sync or parameter mismatch")
    return dict(local_variants=len(local), reduced_sha=next(iter(reduced)), updated_sha=next(iter(weights)),
                ranks=world, accumulation=accum, learning_rate=expected_lr)


@torch.no_grad()
def capture(model, rows, plans):
    model.eval()
    controls = select_controls(rows)
    results = []
    for index, row in enumerate(controls):
        plan = plans[row["id"]]
        wav, targets = _audio(row, model)
        if audio_digest(wav) != plan["pcm_sha256"]:
            raise RuntimeError("Waveform changed")
        system, parts = encode_turns(model, wav, targets, row["natural_end"], plan["turns"])
        tree = build_tree(system, parts)
        logits = tree_logits(model, tree)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite reload logits")
        teacher = dict(positions=_check_positions(system, parts, tree), labels=tree.labels.tolist(),
                       logits=_digest([("packed", logits)]),
                       speech=[_digest([("speech", t.speech)]) for t in parts])
        free = _free(model, row, wav, plan, teacher)
        if not index and not any(a["encoder_start_sample"] > 0 for a in free["actions"]):
            raise RuntimeError("Long context never rolled")
        results.append(dict(id=row["id"], samples=len(wav), natural_end=row["natural_end"],
                            empty_turns=[i for i, (_, ids) in enumerate(targets) if not ids],
                            teacher=teacher, free=free))
    return dict(weights=_fingerprints(model), controls=results)


def replay(args, model_args, rows, dataset_sha, world, accum, lr):
    from stage01.paired_preflight import CONTROL, PLANS

    if dataset_sha != CONTROL or sha256(args.retain_plan) != PLANS["fixed18"]:
        raise RuntimeError("Unpinned DDP manifest or plan")
    summary = json.loads((args.output_dir / "training_summary.json").read_text())
    checkpoint = args.output_dir / "step_1"
    metadata = json.loads((checkpoint / "checkpoint.json").read_text())
    if (summary["mode"] != "ddp_smoke18" or summary["optimizer_steps"] != 1 or summary["world_size"] != world
            or summary["manifest_sha256"] != dataset_sha or summary["retain_plan_sha256"] != sha256(args.retain_plan)
            or metadata["optimizer_step"] != 1 or metadata["train_manifest_sha256"] != dataset_sha):
        raise RuntimeError("DDP receipt or checkpoint provenance mismatch")
    sync = check_ranks(args.output_dir, world, accum, lr, rows)
    plans = load_plans(args.retain_plan, rows, mode="fixed18")
    device = set_local_device(0)
    if device.type != "npu":
        raise RuntimeError("NPU required for DDP reload")
    model = WhisperQwenSTModel.from_simulsense_dir(**model_args, device=device,
                                                   joint_sft_checkpoint=str(checkpoint))
    rebuilt = capture(model, smoke_batch(rows), plans)
    _write_json(args.output_dir / "post_reload18.json", rebuilt)
    _require_exact(json.loads((args.output_dir / "pre_reload18.json").read_text()), rebuilt)
    _write_json(args.output_dir / "ddp18_pass.json", dict(sync=sync, exact=True,
                checkpoint=sha256(checkpoint / "checkpoint.json")))
    print("FIXED18_DDP_RELOAD_EXACT", flush=True)

"""Run the isolated next-sentence-onset recovery experiment on one 8-NPU node."""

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
from torch.nn.parallel import DistributedDataParallel

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import set_local_device
from proposed_modules.joint_sft_checkpoint import PROTOCOL, save_joint_sft_checkpoint, sha256
from stage01.recovery_onset_objective import load_onset_pair
from stage01.recovery_sft_objective import auxiliary_weight, recovery_weights
from stage01.train_multiturn_sft import _write_json
from stage01.train_recovery_sft import PEAK_LR, UPDATES, RecoveryTrainer, _backward, _lr
from stage01.train_sft_v2 import ACCUM, EXCLUDED_NODE, SEED, WORLD, _audio, _order, _read_rows, _touched_groups


def _frozen_inputs(args):
    rows = _read_rows(args.manifest, 8000)
    manifest_sha = sha256(args.manifest)
    initial = json.loads((args.anchor / "checkpoint.json").read_bytes())
    if initial["train_manifest_sha256"] != manifest_sha or initial["optimizer_step"] != 1000:
        raise ValueError("The natural training trajectories must match the old step1000 anchor")
    pairs = [json.loads(line) for line in args.pairs.read_bytes().splitlines()]
    pair_sha = sha256(args.pairs)
    audit = json.loads(args.audit.read_bytes())
    conditions = {bool(row["complete_target_zh"]) for row in pairs}
    if (audit["pair_sha256"] != pair_sha or audit["verified_pairs"] != WORLD * UPDATES
            or audit["excluded_overlap"] != 0 or audit["confirm50_opened"] is not False
            or len(pairs) != WORLD * UPDATES or len({row["talk_id"] for row in pairs}) != len(pairs)
            or conditions != {False, True} or sum(bool(row["complete_target_zh"]) for row in pairs) != len(pairs) // 2):
        raise ValueError("Onset training pairs did not match the independently verified balanced cohort")
    eval_audit = json.loads(args.eval_audit.read_bytes())
    heldout = [json.loads(line) for line in args.eval_pairs.read_bytes().splitlines()]
    heldout_ids = {row["talk_id"] for row in heldout}
    if (eval_audit["pairs_sha256"] != sha256(args.eval_pairs) or eval_audit["confirm50_opened"] is not False
            or len(heldout) != len(heldout_ids) or len(heldout_ids) != 24
            or heldout_ids & {Path(row["wav_path"]).stem for row in rows}):
        raise ValueError("Fresh validation cohort is not isolated from training")
    return rows, pairs, manifest_sha, pair_sha


def _auxiliary_token_means(pairs, tokenizer):
    covered = [len(tokenizer.encode(row["complete_target_zh"], add_special_tokens=False)) + 1 for row in pairs]
    withheld = [len(tokenizer.encode(row["withheld_target_zh"], add_special_tokens=False)) + 1 for row in pairs]
    return sum(covered) / len(covered), sum(withheld) / len(withheld)


def _auxiliary_coefficients(args, pair, covered, withheld, tokenizer, means):
    covered_mean, withheld_mean = means
    if args.arm in ("primary", "primary_token"):
        covered_base = withheld_base = 0.0
    elif args.arm in ("covered", "covered_token", "control"):
        covered_base, withheld_base = 0.25, 0.0
    elif args.arm in ("recovery", "recovery_token"):
        covered_base, withheld_base = recovery_weights(enabled=True)
    else:
        raise ValueError(f"Unsupported onset training arm: {args.arm}")
    mode = "token" if args.arm.endswith("_token") else args.weight_mode
    covered_count = len(covered[-1][1]) + 1
    withheld_count = len(withheld[-1][1]) + 1
    return (
        auxiliary_weight(covered_base, covered_count, mode=mode, mean_token_count=covered_mean),
        auxiliary_weight(withheld_base, withheld_count, mode=mode, mean_token_count=withheld_mean),
        {"covered": covered_count, "withheld": withheld_count, "mode": mode},
    )


def _train(args, model, rows, pairs, manifest_sha, pair_sha, rank):
    trainer = RecoveryTrainer(model)
    ddp = DistributedDataParallel(trainer, device_ids=[rank], broadcast_buffers=False)
    named = dict(model.named_parameters())
    trainable = [parameter for parameter in named.values() if parameter.requires_grad]
    initial = {name: parameter.detach().cpu().clone() for name, parameter in named.items() if parameter.requires_grad}
    frozen = {name: parameter._version for name, parameter in named.items() if not parameter.requires_grad}
    optimizer = torch.optim.AdamW(trainable, lr=PEAK_LR, fused=False, foreach=False)
    token_means = _auxiliary_token_means(pairs, model.tokenizer)
    data_order = _order(rows, rank)
    args.output_dir.mkdir(exist_ok=True)
    with (args.output_dir / f"rank_{rank}.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        for step in range(1, UPDATES + 1):
            optimizer.zero_grad(set_to_none=True)
            primary = []
            for _, row in islice(data_order, ACCUM):
                wav, turns = _audio(row, model)
                with ddp.no_sync():
                    primary.append({"id": row["id"], **_backward(ddp, wav, turns, row["natural_end"], 1 / ACCUM)})
            pair = pairs[(step - 1) * WORLD + rank]
            wav, covered, withheld = load_onset_pair(pair, model)
            covered_weight, withheld_weight, weight_info = _auxiliary_coefficients(
                args, pair, covered, withheld, model.tokenizer, token_means,
            )
            with ddp.no_sync():
                covered_stat = _backward(ddp, wav, covered, False, covered_weight, auxiliary=True)
            withheld_stat = _backward(ddp, wav, withheld, False, withheld_weight, auxiliary=True)
            covered_stat["weight"] = covered_weight
            withheld_stat["weight"] = withheld_weight
            weight_info.update({"covered_weight": covered_weight, "withheld_weight": withheld_weight})
            learning_rate = _lr(step)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
            if not (math.isfinite(grad_norm) and grad_norm > 0):
                raise RuntimeError("Non-positive onset or nonfinite training gradient")
            entry = {"step": step, "primary": primary, "pair_id": pair["id"], "covered": covered_stat,
                     "withheld": withheld_stat, "auxiliary_weighting": weight_info,
                     "learning_rate": learning_rate, "grad_norm": grad_norm}
            if step == 1:
                entry["gradients"] = _touched_groups(trainer.groups, None)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.step()
            if step == 1:
                entry["updates"] = _touched_groups(trainer.groups, initial)
                if any(named[name].grad is not None or named[name]._version != version for name, version in frozen.items()):
                    raise RuntimeError("A frozen parameter changed during onset training")
                initial.clear()
                entry["frozen_unchanged"] = True
            ledger.write(json.dumps(entry, allow_nan=False) + "\n")
            print(f"ONSET_TRAIN_STEP arm={args.arm} rank={rank} step={step} grad_norm={grad_norm:.6f}", flush=True)
    torch.distributed.barrier()
    if rank == 0:
        checkpoint = args.output_dir / f"step_{UPDATES}"
        save_joint_sft_checkpoint(model, checkpoint, step=UPDATES, manifest_sha256=manifest_sha)
        _write_json(args.output_dir / "training_summary.json", {
            "arm": args.arm, "optimizer_steps_after_anchor": UPDATES, "world_size": WORLD,
            "global_batch": WORLD * ACCUM, "manifest_sha256": manifest_sha, "pair_sha256": pair_sha,
            "checkpoint_sha256": sha256(checkpoint / "checkpoint.json"),
            "initial_checkpoint_sha256": sha256(args.anchor / "checkpoint.json"),
            "auxiliary_weight_mode": args.weight_mode,
            "auxiliary_token_means": {"covered": token_means[0], "withheld": token_means[1]},
            "confirm50_opened": False,
        })
    torch.distributed.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(
        "validate", "primary", "covered", "recovery", "control", "primary_token", "covered_token", "recovery_token",
    ))
    for name in ("manifest", "pairs", "audit", "eval-pairs", "eval-audit", "anchor"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("whisper-path", "qwen-path", "simulsense-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--weight-mode", choices=("row", "token"), default="row")
    args = parser.parse_args()
    sys.modules.setdefault("bitsandbytes", None)
    data = _frozen_inputs(args)
    if args.arm == "validate":
        print("ONSET_TRAIN_MANIFESTS_OK", len(data[0]), len(data[1]), *data[2:])
        return
    if any(getattr(args, name) is None for name in ("whisper_path", "qwen_path", "simulsense_dir", "output_dir")):
        parser.error("Training requires all model paths and an output directory")
    rank = int(os.environ.get("RANK", "-1"))
    if (socket.gethostname().split(".", 1)[0] == EXCLUDED_NODE or int(os.environ.get("WORLD_SIZE", "0")) != WORLD
            or not 0 <= rank < WORLD or rank != int(os.environ.get("LOCAL_RANK", "-1"))):
        raise RuntimeError("Onset training requires one eligible 8-NPU node")
    device = set_local_device(rank)
    if device.type != "npu":
        raise RuntimeError("CPU fallback is not allowed")
    torch.manual_seed(SEED)
    torch.distributed.init_process_group(backend="hccl")
    try:
        model = WhisperQwenSTModel.from_simulsense_dir(
            **PROTOCOL, device=device, joint_sft_checkpoint=str(args.anchor), whisper_path=str(args.whisper_path),
            qwen_path=str(args.qwen_path), simulsense_dir=str(args.simulsense_dir),
        )
        _train(args, model, *data, rank)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

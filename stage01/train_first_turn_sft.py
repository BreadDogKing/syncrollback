"""Matched five-step continuation with a first-turn write/wait CE treatment."""

from __future__ import annotations

import argparse
from itertools import islice
import json
import math
import os
from pathlib import Path
import socket
import sys

from stage01.first_turn_sft_objective import CHUNK, PAIR_STRENGTH, branch_targets, pair_weights, read_pcm


UPDATES = 5
TOTAL_LABELS = 222


def frozen_inputs(args):
    from proposed_modules.joint_sft_checkpoint import FILES, PROTOCOL, sha256
    from stage01.train_sft_v2 import WORLD, _read_rows

    rows = _read_rows(args.manifest, 8000)
    manifest_sha = sha256(args.manifest)
    initial = json.loads((args.anchor / "checkpoint.json").read_bytes())
    if (initial["train_manifest_sha256"] != manifest_sha or initial["optimizer_step"] != 500
            or initial["protocol"] != PROTOCOL or set(initial["files_sha256"]) != set(FILES)
            or any(sha256(args.anchor / name) != initial["files_sha256"][name] for name in FILES)):
        raise ValueError("Anchor does not match the short-window 500-step primary cohort and weights")
    assess = json.loads(args.eval_audit.read_bytes())
    eval_cases = [json.loads(line) for line in args.eval_cases.read_bytes().splitlines()]
    if (assess["confirm50_opened"] is not False or assess["fixture_sha256"] != sha256(args.eval_cases)
            or len(eval_cases) != 87 or len({row["id"] for row in eval_cases}) != 87):
        raise ValueError("Expected the locked 87-case mechanism fixture")
    policy_exclusions = set(args.exclusions.read_text().split())
    confirmation_lock = json.loads(args.confirm_lock.read_bytes())
    if confirmation_lock["train_exclusion_sha256"] != sha256(args.exclusions):
        raise ValueError("Train exclusions differ from the frozen confirmation lock")
    evaluation_talks = {row["talk"] for row in eval_cases}
    if {Path(row["wav_path"]).stem for row in rows} & (evaluation_talks | policy_exclusions):
        raise ValueError("Primary training overlaps protected evaluation talks")
    stock = json.loads(args.pairs.read_bytes())
    pairs = stock["records"]
    if (stock["confirm50_opened"] is not False or stock["total_labels"] != TOTAL_LABELS
            or len(pairs) != WORLD * UPDATES or len({pair["talk"] for pair in pairs}) != len(pairs)):
        raise ValueError("Expected the revised 40-talk stock, one pair per talk")
    hashes = set()
    for pair in pairs:
        if pair["talk"] in policy_exclusions or pair["talk"] in evaluation_talks:
            raise ValueError("Auxiliary training overlaps protected evaluation talks")
        write, wait = pair["positive"], pair["negative"]
        if (not write["reference"] or write["target_text"] != write["reference"] or wait["target_text"] != ""
                or wait.get("reference", "") != "" or write["wav_path"] != wait["wav_path"]
                or write["start_sample"] % CHUNK != wait["start_sample"] % CHUNK
                or abs(write["start_sample"] - wait["start_sample"]) < CHUNK
                or not write["start_sample"] <= write["native_start"] < write["native_end"] <= write["start_sample"] + CHUNK):
            raise ValueError("Invalid aligned write/wait pair")
        for branch in (write, wait):
            if (Path(branch["wav_path"]).stem != pair["talk"] or branch["talk_id"] != pair["talk"]
                    or branch["pcm_sha256"] in hashes):
                raise ValueError("PCM identity or reuse violation")
            read_pcm(branch)
            hashes.add(branch["pcm_sha256"])
    return rows, pairs, manifest_sha, sha256(args.pairs)


def tokenized_pairs(pairs, tokenizer, stop_ids):
    prepared = []
    for pair in pairs:
        write = branch_targets(pair["positive"], tokenizer, stop_ids, expect_body=True)
        wait = branch_targets(pair["negative"], tokenizer, stop_ids, expect_body=False)
        if len(write[0][1]) != pair["body_tokens"]:
            raise ValueError("Actual body token count changed from frozen text review")
        prepared.append((write, wait))
    observed_total = sum(len(write[0][1]) + 2 for write, _ in prepared)
    if observed_total != TOTAL_LABELS:
        raise ValueError("Training labels differ from the frozen token audit")
    return prepared, observed_total / len(prepared)


def train(args, model, rows, pairs, manifest_sha, pair_sha, rank):
    import numpy as np
    import torch
    from torch.nn.parallel import DistributedDataParallel

    from proposed_modules.joint_sft_checkpoint import save_joint_sft_checkpoint, sha256
    from stage01.train_multiturn_sft import _write_json
    from stage01.train_recovery_sft import PEAK_LR, RecoveryTrainer, _backward, _lr
    from stage01.train_sft_v2 import ACCUM, WORLD, _audio, _order, _touched_groups

    trainer = RecoveryTrainer(model)
    ddp = DistributedDataParallel(trainer, device_ids=[rank], broadcast_buffers=False)
    named = dict(model.named_parameters())
    trainable = [parameter for parameter in named.values() if parameter.requires_grad]
    initial = {name: parameter.detach().cpu().clone() for name, parameter in named.items() if parameter.requires_grad}
    frozen = {name: parameter._version for name, parameter in named.items() if not parameter.requires_grad}
    optimizer = torch.optim.AdamW(trainable, lr=PEAK_LR, fused=False, foreach=False)
    turns, mean_labels = tokenized_pairs(pairs, model.tokenizer, model._stop_token_ids)
    data_order = _order(rows, rank)
    args.output_dir.mkdir(exist_ok=True)
    with (args.output_dir / f"rank_{rank}.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        for step in range(1, UPDATES + 1):
            optimizer.zero_grad(set_to_none=True)
            primary = []
            for _, row in islice(data_order, ACCUM):
                wav, targets = _audio(row, model)
                with ddp.no_sync():
                    stat = _backward(ddp, wav, targets, row["natural_end"], 1 / ACCUM)
                primary.append({"id": row["id"], **stat})
            index = (step - 1) * WORLD + rank
            pair = pairs[index]
            write, wait = turns[index]
            counts = len(write[0][1]) + 1, 1
            write_weight, wait_weight = pair_weights(counts, mean_pair_labels=mean_labels, enabled=args.arm == "paired")
            write_wav, wait_wav = [np.frombuffer(read_pcm(pair[key]), dtype="<i2").astype(np.float32) / 32768.0
                                   for key in ("positive", "negative")]
            with ddp.no_sync():
                write_stat = _backward(ddp, write_wav, write, False, write_weight)
            wait_stat = _backward(ddp, wait_wav, wait, False, wait_weight)
            if (write_stat["labels"], wait_stat["labels"]) != counts:
                raise RuntimeError("CE labels differ from audited first-turn token weights")
            learning_rate = _lr(step)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError("Nonfinite or zero gradient in first-turn continuation")
            entry = {"step": step, "primary": primary, "pair_index": index, "pair_talk": pair["talk"],
                     "pcm_sha256": [pair[key]["pcm_sha256"] for key in ("positive", "negative")],
                     "write": {**write_stat, "weight": write_weight}, "wait": {**wait_stat, "weight": wait_weight},
                     "learning_rate": learning_rate, "grad_norm": grad_norm}
            if step == 1:
                entry["gradients"] = _touched_groups(trainer.groups, None)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.step()
            if step == 1:
                entry["updates"] = _touched_groups(trainer.groups, initial)
                initial.clear()
                if any(named[name].grad is not None or named[name]._version != version for name, version in frozen.items()):
                    raise RuntimeError("A frozen parameter changed during first-turn continuation")
                entry["frozen_unchanged"] = True
            ledger.write(json.dumps(entry, allow_nan=False) + "\n")
            print(f"FIRST_TURN_TRAIN_STEP arm={args.arm} rank={rank} step={step} grad_norm={grad_norm:.6f}", flush=True)
    torch.distributed.barrier()
    if rank == 0:
        checkpoint = args.output_dir / f"step_{UPDATES}"
        save_joint_sft_checkpoint(model, checkpoint, step=500 + UPDATES, manifest_sha256=manifest_sha)
        _write_json(args.output_dir / "training_summary.json", {
            "arm": args.arm, "optimizer_steps_after_anchor": UPDATES, "anchor_step": 500,
            "world_size": WORLD, "global_batch": WORLD * ACCUM, "total_pair_labels": TOTAL_LABELS,
            "auxiliary_strength": PAIR_STRENGTH if args.arm == "paired" else 0.0,
            "manifest_sha256": manifest_sha, "pair_sha256": pair_sha,
            "checkpoint_sha256": sha256(checkpoint / "checkpoint.json"),
            "initial_checkpoint_sha256": sha256(args.anchor / "checkpoint.json"), "confirm50_opened": False,
        })
    torch.distributed.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("validate", "primary", "paired"))
    for name in ("manifest", "pairs", "eval-cases", "eval-audit", "anchor", "exclusions", "confirm-lock"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("whisper-path", "qwen-path", "simulsense-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    sys.modules.setdefault("bitsandbytes", None)
    data = frozen_inputs(args)
    if args.arm == "validate":
        print("FIRST_TURN_FROZEN_INPUTS_OK", len(data[0]), len(data[1]), *data[2:])
        return
    if any(getattr(args, name) is None for name in ("whisper_path", "qwen_path", "simulsense_dir", "output_dir")):
        parser.error("Training requires all model paths and an output directory")

    import torch

    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from proposed_modules.device_compat import set_local_device
    from proposed_modules.joint_sft_checkpoint import PROTOCOL
    from stage01.train_sft_v2 import EXCLUDED_NODE, SEED, WORLD

    rank = int(os.environ.get("RANK", "-1"))
    if (socket.gethostname().split(".", 1)[0] == EXCLUDED_NODE or int(os.environ.get("WORLD_SIZE", "0")) != WORLD
            or not 0 <= rank < WORLD or rank != int(os.environ.get("LOCAL_RANK", "-1"))):
        raise RuntimeError("First-turn continuation requires one eligible eight-NPU node")
    device = set_local_device(rank)
    if device.type != "npu":
        raise RuntimeError("No CPU fallback for first-turn continuation")
    torch.manual_seed(SEED)
    torch.distributed.init_process_group(backend="hccl")
    try:
        model = WhisperQwenSTModel.from_simulsense_dir(
            **PROTOCOL, device=device, joint_sft_checkpoint=str(args.anchor), whisper_path=str(args.whisper_path),
            qwen_path=str(args.qwen_path), simulsense_dir=str(args.simulsense_dir),
        )
        train(args, model, *data, rank)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

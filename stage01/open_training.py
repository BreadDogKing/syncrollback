"""Immutable visit schedule and asynchronous export receipts for the 500-step experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from proposed_modules.joint_sft_checkpoint import FILES, sha256
from stage01.paired_common import publish, require
from stage01.paired_runtime import EXPECTED, expected_visits
from stage01.paired_preflight import INITIAL, CONTROL

MILESTONES = (64, 128, 250, 500)


def locked_visits(rows, rank, path, plans, lr):
    """Verify both epochs against the independent preflight digest before any update."""
    digest = hashlib.sha256()
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(len(records) == 16000, "Incomplete global schedule")
    result = []
    for r in range(8):
        for j, ((epoch, uid), visit) in enumerate(zip(expected_visits(rows, r), records[r::8], strict=True)):
            require(visit == dict(id=uid, rank=r, microbatch=j+1), "Frozen order mismatch")
            digest.update(json.dumps([r, j, epoch, uid, lr(j//4+1, 500), plans[uid]["pcm_sha256"]]).encode())
            if r == rank:
                result.append((epoch, uid))
    require(digest.hexdigest() == EXPECTED, "Order or learning rate differs from preflight")
    return iter(result)


def ready(args, model, step):
    from stage01.verify_fixed18 import _fingerprints
    path = args.output_dir / f"step_{step}"
    meta = json.loads((path / "checkpoint.json").read_bytes())
    require(meta["optimizer_step"] == step and meta["train_manifest_sha256"] == CONTROL and
            set(meta["files_sha256"]) == set(FILES) and
            all(sha256(path / k) == v for k, v in meta["files_sha256"].items()), "Bad export")
    weights = {k: v["sha256"] for k, v in _fingerprints(model, checkpoint_keys=True).items()}
    require(all(weights[k] == INITIAL[k] for k in ("merged_qwen", "whisper")), "Frozen weights drift")
    receipt = dict(step=step, checkpoint=sha256(path / "checkpoint.json"), weights=weights,
                   files=meta["files_sha256"], open_empty=args.open_empty,
                   max_open_empty_turns=args.max_open_empty_turns, mode=args.retain_plan_mode,
                   order=sha256(args.order), initial=INITIAL, order_digest=EXPECTED)
    if args.closed_reference is not None and step == 64:
        old = args.closed_reference
        prev = json.loads((old / "checkpoint.json").read_bytes())
        require(prev["optimizer_step"] == 64 and prev["train_manifest_sha256"] == CONTROL and
                all(sha256(old / name) == prev["files_sha256"][name] for name in FILES),
                "Closed step 64 reference drift")
        receipt["reference"] = dict(checkpoint=sha256(old / "checkpoint.json"),
                                    exact_files={k: meta["files_sha256"][k] == prev["files_sha256"][k]
                                                 for k in FILES})
        from safetensors.torch import load_file
        import torch
        for file in FILES:
            if not file.endswith(".safetensors"):
                continue
            x, y = (load_file(folder / file) for folder in (path, old))
            require(set(x) == set(y), "Reference keys changed")
            receipt["reference"][file] = dict(
                exact=all(torch.equal(x[k], y[k]) for k in x),
                max_abs=max(float((x[k].float()-y[k].float()).abs().max()) for k in x))
    publish(args.output_dir / f"step_{step}.ready", receipt)

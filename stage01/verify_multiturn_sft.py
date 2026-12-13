"""Fail closed on missing one-epoch evidence or an incomplete protocol gate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from stage01.prompt_diagnostic import _read_jsonl, _repeated_cjk_phrases, _score_mode, _validate_run
from stage01.train_multiturn_sft import _write_json, file_sha256


def audit_training(root: Path, manifest: Path, steps: int) -> None:
    from safetensors import safe_open
    import torch

    records = _read_jsonl(manifest)
    summary = json.loads((root / "training_summary.json").read_text())
    weights = root / "adapter/adapter_model.safetensors"
    expected = dict(
        epochs=1, rows=len(records), optimizer_steps=steps, world_size=8,
        manifest_sha256=file_sha256(manifest), weights_only=True,
        adapter_sha256=file_sha256(weights),
    )
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError("Training summary is missing data, step, or weights provenance")
    expected_ids = {row["id"] for row in records}
    seen = set()
    for rank in range(8):
        rows = _read_jsonl(root / f"rank_{rank}.jsonl")
        stats = json.loads((root / f"rank_{rank}.summary.json").read_text())
        if len(rows) != len(records) // 8 or stats["rows"] != len(rows) or stats["steps"] != steps:
            raise ValueError(f"Incomplete rank {rank}")
        if {row["step"] for row in rows if row["step"]} != set(range(1, steps + 1)):
            raise ValueError(f"Missing optimizer step evidence on rank {rank}")
        for row in rows:
            if row["id"] in seen or row["id"] not in expected_ids or not math.isfinite(row["loss"]):
                raise ValueError(f"Invalid training row {row['id']}")
            seen.add(row["id"])
    if seen != expected_ids:
        raise ValueError("Training ledgers do not cover the manifest exactly once")
    with safe_open(weights, framework="pt", device="cpu") as adapter:
        keys = list(adapter.keys())
        if not keys or any(not key.endswith(("lora_A.weight", "lora_B.weight")) for key in keys):
            raise ValueError("Export is not weights-only LoRA")
        nonzero_delta = False
        for key in keys:
            tensor = adapter.get_tensor(key)
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"Nonfinite adapter tensor: {key}")
            if key.endswith("lora_B.weight") and torch.count_nonzero(tensor).item():
                nonzero_delta = True
        if not nonzero_delta:
            raise ValueError("Export contains no learned LoRA delta")
    _write_json(root / "verified_training.json", dict(expected, verified=True))
    print("SFT_COVERAGE_AND_EXPORT_VERIFIED", len(seen), steps, flush=True)


def audit_gate(root: Path, acoustic: Path) -> bool:
    manifest = _read_jsonl(acoustic / "combined_35.jsonl")
    gate = root / "gate"
    if len(manifest) != 35:
        raise ValueError("Invalid gate input coverage")
    predictions = _validate_run(manifest, gate, expected_prompt_mode="standard")
    untrained = _validate_run(manifest, acoustic / "window_normalize", expected_prompt_mode="standard")
    summary = json.loads((gate / "run_summary.json").read_text())
    training = json.loads((root / "epoch1/training_summary.json").read_text())
    expected = dict(
        whisper_padding_mask=False, whisper_left_context_ms=0, whisper_do_normalize=True,
        external_tail_truncation_enabled=False, multiturn_adapter_dir=str(root / "epoch1/adapter"),
        max_new_tokens=training["max_new_tokens"],
    )
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError("Post-SFT run differs from the declared acoustic/decode protocol")
    prior_turns = _read_jsonl(acoustic / "window_normalize/turn_audit.jsonl")
    if not prior_turns or any(
        turn["stop_reason"] != "eos" or turn["model_emitted_eos"] is not True
        or turn["raw_draft_tokens"] >= min(48, training["max_new_tokens"])
        for turn in prior_turns
    ):
        raise ValueError("Untrained arm is not invariant to the verified target decode cap")
    scores = {}
    for split, section in (("sanity", slice(0, 15)), ("holdout20", slice(15, 35))):
        before = _score_mode(manifest[section], untrained[section])
        after = _score_mode(manifest[section], predictions[section])
        scores[split] = dict(before=before, after=after, automatic_pass=(
            after["empty_predictions"] == 0 and after["repeated_cjk_6gram_utterances"] <= 1
            and after["BLEU"] >= before["BLEU"]
        ))
    passed = all(split["automatic_pass"] for split in scores.values())
    rows = []
    for index, (record, before, after) in enumerate(zip(manifest, untrained, predictions)):
        rows.append({
            "split": "sanity" if index < 15 else "holdout20", "id": record["id"],
            "source": record["source_text"], "reference": record["target_text"],
            "before": before["prediction"], "after": after["prediction"],
            "after_repeated_cjk_6grams": _repeated_cjk_phrases(after["prediction"]),
        })
    _write_json(root / "protocol_gate.json", {
        "status": "awaiting_omission_review" if passed else "automatic_gate_failed",
        "automatic_pass": passed, "protocol_frozen": False,
        "splits": scores, "per_utterance": rows,
    })
    print("SFT_PROTOCOL_GATE", passed, json.dumps(scores), flush=True)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("training")
    train.add_argument("--root", type=Path, required=True)
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--steps", type=int, required=True)
    gate = sub.add_parser("gate")
    gate.add_argument("--root", type=Path, required=True)
    gate.add_argument("--acoustic", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "training":
        audit_training(args.root, args.manifest, args.steps)
    elif not audit_gate(args.root, args.acoustic):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Validate matched 960 ms no-retain readbacks, without a quality claim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_turn_grid(records: list[dict], audits: list[dict]) -> dict[str, int]:
    expected = []
    for record in records:
        for index, turn in enumerate(record["turns"]):
            final = index == len(record["turns"]) - 1
            if turn["end_sample"] != 15360 * (index + 1):
                raise ValueError("Expected full 960 ms manifest windows")
            expected.append({
                "utt_id": record["id"], "turn_idx": index, "is_final_turn": final,
                "chunk_start_ms": 960 * index, "chunk_end_ms": 960 * (index + 1),
                "num_audio_frames_in_turn": 48, "committed_audio_frames": 48,
                "actual_resubmitted_old_frames": 0, "planned_retain_frames": 0,
                "external_rule_truncated": False,
            })
    if not expected or len(audits) != len(expected):
        raise ValueError("Incomplete turn ledger")
    natural = final_natural = immediate = 0
    for actual, target in zip(audits, expected):
        for field, value in target.items():
            if actual.get(field) != value:
                raise ValueError(f"{target['utt_id']}: protocol drift on {field}")
        eos = actual["stop_reason"] == "eos"
        if actual["model_emitted_eos"] is not eos:
            raise ValueError("Inconsistent EOS record")
        natural += eos
        final_natural += eos and target["is_final_turn"]
        immediate += actual["immediate_eos_wait"] is True
    return {"turns": len(audits), "natural_eos": natural, "final_natural_eos": final_natural,
            "immediate_eos": immediate}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    records = read_jsonl(args.dev_manifest)
    ids = [record["id"] for record in records]
    if len(ids) != 4 or len(set(ids)) != len(ids):
        raise ValueError("Expected four unique development windows")
    training = json.loads((args.root / "smoke/training_summary.json").read_text(encoding="utf-8"))
    if training["chunk_samples"] != 15360 or training["max_new_tokens"] != 100:
        raise ValueError("Wrong training grid or cap")
    metrics = {}
    for name, adapter in [("base", None), ("readback", str(args.root / "smoke/adapter"))]:
        arm = args.root / name
        summary = json.loads((arm / "run_summary.json").read_text(encoding="utf-8"))
        expected = {
            "policy": "no_retain", "tgt_lang": "zh", "chunk_ms": 960, "max_new_tokens": 100,
            "whisper_padding_mask": False, "whisper_left_context_ms": 0,
            "whisper_do_normalize": True, "streaming_prompt_mode": "standard",
            "num_utterances": len(ids), "external_tail_truncation_enabled": False,
            "multiturn_adapter_dir": adapter,
        }
        if any(summary.get(field) != value for field, value in expected.items()):
            raise ValueError(f"Incompatible {name} summary")
        predictions = read_jsonl(arm / "instances.omnisteval.jsonl")
        if [row["index"] for row in predictions] != ids:
            raise ValueError(f"{name} prediction coverage differs from manifest")
        metrics[name] = verify_turn_grid(records, read_jsonl(arm / "turn_audit.jsonl"))
        metrics[name]["empty_predictions"] = sum(not row["prediction"].strip() for row in predictions)
    final_eos_pass = all(arm["final_natural_eos"] == len(ids) for arm in metrics.values())
    report = {"scope": "hardware_smoke_only", "final_eos_pass": final_eos_pass,
              "protocol_frozen": False, "arms": metrics}
    with (args.root / "readback_verified.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("SFT_960MS_READBACK", json.dumps(report), flush=True)
    if not final_eos_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Audit the eight zero-training Whisper acoustic protocol conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .prompt_diagnostic import _read_jsonl, _repeated_cjk_phrases, _score_mode, _validate_run


ACOUSTIC_CONDITIONS = {
    name: {
        "whisper_padding_mask": "mask" in name.split("_"),
        "whisper_left_context_ms": 0 if "window" in name.split("_") else -1,
        "whisper_do_normalize": "normalize" in name.split("_"),
    }
    for name in (
        "baseline", "mask", "window", "normalize",
        "mask_window", "mask_normalize", "window_normalize", "mask_window_normalize",
    )
}


def build_acoustic_diagnostic_report(
    *,
    sanity_manifest: str | Path,
    holdout_manifest: str | Path,
    run_root: str | Path,
) -> dict[str, Any]:
    splits = {
        "sanity": _read_jsonl(Path(sanity_manifest)),
        "holdout20": _read_jsonl(Path(holdout_manifest)),
    }
    manifest = splits["sanity"] + splits["holdout20"]
    root = Path(run_root)
    conditions = {}
    per_utterance = []
    for name, config in ACOUSTIC_CONDITIONS.items():
        output = root / name
        predictions = _validate_run(manifest, output, expected_prompt_mode="standard")
        summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
        for key, expected in config.items():
            if summary.get(key) != expected:
                raise ValueError(f"{output} has incompatible {key}, expected {expected!r}")
        split_scores = {}
        offset = 0
        for split_name, records in splits.items():
            split_predictions = predictions[offset : offset + len(records)]
            offset += len(records)
            scores = _score_mode(records, split_predictions)
            scores["automatic_repetition_pass"] = scores["repeated_cjk_6gram_utterances"] <= 1
            scores["automatic_empty_pass"] = scores["empty_predictions"] == 0
            split_scores[split_name] = scores
            for record, prediction in zip(records, split_predictions):
                text = str(prediction.get("prediction") or "").strip()
                per_utterance.append({
                    "condition": name,
                    "split": split_name,
                    "id": record.get("id", record.get("utt_id")),
                    "source_text": record.get("source_text", ""),
                    "target_text": record.get("target_text", record.get("ref", "")),
                    "prediction": text,
                    "repeated_cjk_6grams": _repeated_cjk_phrases(text),
                })
        conditions[name] = {
            "config": config,
            "coverage_and_final_eos_pass": True,
            "splits": split_scores,
            "automatic_gate_pass": all(
                scores["automatic_repetition_pass"] and scores["automatic_empty_pass"]
                for scores in split_scores.values()
            ),
        }
    candidates = [name for name, result in conditions.items() if result["automatic_gate_pass"]]
    return {
        "status": "awaiting_manual_review" if candidates else "automatic_gate_failed",
        "comparison": "Whisper padding mask, extra left context, and waveform normalization factorial diagnostic",
        "streaming_prompt_mode": "standard",
        "chunk_ms": 1000,
        "manual_omission_review_required": True,
        "automatic_candidates": candidates,
        "conditions": conditions,
        "per_utterance": per_utterance,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanity-manifest", required=True, type=Path)
    parser.add_argument("--holdout-manifest", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    report = build_acoustic_diagnostic_report(
        sanity_manifest=args.sanity_manifest,
        holdout_manifest=args.holdout_manifest,
        run_root=args.run_root,
    )
    (args.run_root / "acoustic_diagnostic_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "per_utterance"}, indent=2))


if __name__ == "__main__":
    main()

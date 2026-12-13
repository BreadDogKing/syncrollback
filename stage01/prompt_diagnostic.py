from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Sequence

import sacrebleu


def _read_jsonl(path: Path) -> list[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _repeated_cjk_phrases(text: str, min_chars: int = 6) -> list[str]:
    compact = "".join(re.findall(r"[\u3400-\u9fff]", text))
    repeated = {
        compact[start : start + min_chars]
        for start in range(max(0, len(compact) - min_chars + 1))
        if compact.count(compact[start : start + min_chars]) > 1
    }
    return sorted(repeated, key=lambda phrase: (-len(phrase), phrase))


def _validate_run(
    manifest: Sequence[Dict[str, Any]],
    output_dir: Path,
    *,
    expected_prompt_mode: str,
) -> list[Dict[str, Any]]:
    expected_ids = [str(record.get("id") or record.get("utt_id") or "") for record in manifest]
    if not expected_ids or any(not uid for uid in expected_ids) or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("manifest IDs must be non-empty and unique")

    summary = json.loads((output_dir / "run_summary.json").read_text(encoding="utf-8"))
    expected_summary = {
        "policy": "no_retain",
        "tgt_lang": "zh",
        "chunk_ms": 1000,
        "num_utterances": len(manifest),
        "streaming_prompt_mode": expected_prompt_mode,
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            raise ValueError(
                f"{output_dir} has incompatible run summary {key}: "
                f"expected {expected!r}, got {summary.get(key)!r}"
            )

    predictions = _read_jsonl(output_dir / "instances.omnisteval.jsonl")
    prediction_ids = [str(row.get("index") or row.get("id") or row.get("utt_id") or "") for row in predictions]
    if prediction_ids != expected_ids:
        raise ValueError(f"{output_dir} prediction coverage/order mismatch")

    audit_rows = _read_jsonl(output_dir / "turn_audit.jsonl")
    grouped: Dict[str, list[Dict[str, Any]]] = {}
    for row in audit_rows:
        uid = str(row.get("utt_id") or "")
        if uid not in expected_ids:
            raise ValueError(f"{output_dir} contains unexpected audit ID {uid!r}")
        grouped.setdefault(uid, []).append(row)
    if list(grouped) != expected_ids:
        raise ValueError(f"{output_dir} audit coverage/order mismatch")
    for uid in expected_ids:
        turns = grouped[uid]
        if [int(row.get("turn_idx", -1)) for row in turns] != list(range(len(turns))):
            raise ValueError(f"{output_dir} has invalid turn indices for {uid}")
        if [bool(row.get("is_final_turn", False)) for row in turns] != [False] * (len(turns) - 1) + [True]:
            raise ValueError(f"{output_dir} has invalid final-turn coverage for {uid}")
        final_turn = turns[-1]
        if final_turn.get("stop_reason") != "eos" or final_turn.get("model_emitted_eos") is not True:
            raise ValueError(f"{output_dir} final EOS missing for {uid}")
    return predictions


def _score_mode(manifest: Sequence[Dict[str, Any]], predictions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    hypotheses = [str(row.get("prediction") or "").strip() for row in predictions]
    references = [str(row.get("target_text") or row.get("ref") or "").strip() for row in manifest]
    if any(not reference for reference in references):
        raise ValueError("prompt diagnostic requires a non-empty target reference for every row")
    return {
        "samples": len(hypotheses),
        "empty_predictions": sum(not hypothesis for hypothesis in hypotheses),
        "repeated_cjk_6gram_utterances": sum(bool(_repeated_cjk_phrases(hypothesis)) for hypothesis in hypotheses),
        "BLEU": float(sacrebleu.corpus_bleu(hypotheses, [references], tokenize="zh").score),
        "chrF": float(sacrebleu.corpus_chrf(hypotheses, [references]).score),
    }


def build_prompt_diagnostic_report(
    *,
    sanity_manifest: str | Path,
    holdout_manifest: str | Path,
    run_root: str | Path,
) -> Dict[str, Any]:
    root = Path(run_root)
    manifest_paths = {
        "sanity": Path(sanity_manifest),
        "holdout20": Path(holdout_manifest),
    }
    split_reports: Dict[str, Any] = {}
    per_utterance = []
    for split_name, manifest_path in manifest_paths.items():
        manifest = _read_jsonl(manifest_path)
        standard_predictions = _validate_run(
            manifest,
            root / split_name / "standard",
            expected_prompt_mode="standard",
        )
        new_predictions = _validate_run(
            manifest,
            root / split_name / "new_speech_only",
            expected_prompt_mode="new_speech_only",
        )
        standard_metrics = _score_mode(manifest, standard_predictions)
        new_metrics = _score_mode(manifest, new_predictions)
        split_reports[split_name] = {
            "num_utterances": len(manifest),
            "complete": True,
            "standard": standard_metrics,
            "new_speech_only": new_metrics,
            "delta_new_speech_only_minus_standard": {
                "BLEU": new_metrics["BLEU"] - standard_metrics["BLEU"],
                "chrF": new_metrics["chrF"] - standard_metrics["chrF"],
            },
            "automatic_checks": {
                "new_prompt_empty_predictions_pass": new_metrics["empty_predictions"] == 0,
                "new_prompt_repetition_pass": new_metrics["repeated_cjk_6gram_utterances"] <= 1,
                "manual_omission_review_required": True,
            },
        }
        for record, standard, new in zip(manifest, standard_predictions, new_predictions):
            standard_text = str(standard.get("prediction") or "").strip()
            new_text = str(new.get("prediction") or "").strip()
            per_utterance.append(
                {
                    "split": split_name,
                    "id": str(record.get("id") or record.get("utt_id") or ""),
                    "source_text": record.get("source_text", ""),
                    "target_text": record.get("target_text", record.get("ref", "")),
                    "standard_prediction": standard_text,
                    "new_speech_only_prediction": new_text,
                    "standard_repeated_cjk_6grams": _repeated_cjk_phrases(standard_text),
                    "new_speech_only_repeated_cjk_6grams": _repeated_cjk_phrases(new_text),
                }
            )

    return {
        "status": "awaiting_manual_review",
        "comparison": "same incremental Raw-KV protocol, weights, and 1000ms chunk schedule; prompt instruction only differs",
        "splits": split_reports,
        "per_utterance": per_utterance,
        "manual_review_required": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the En->Zh incremental-prompt diagnostic.")
    parser.add_argument("--sanity-manifest", required=True, type=Path)
    parser.add_argument("--holdout-manifest", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()

    report = build_prompt_diagnostic_report(
        sanity_manifest=args.sanity_manifest,
        holdout_manifest=args.holdout_manifest,
        run_root=args.run_root,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def repeated_cjk_phrases(text: str, *, min_chars: int = 6) -> list[str]:
    compact = "".join(re.findall(r"[\u3400-\u9fff]", text))
    repeated = {
        compact[start : start + min_chars]
        for start in range(max(0, len(compact) - min_chars + 1))
        if compact.count(compact[start : start + min_chars]) > 1
    }
    return sorted(repeated, key=lambda phrase: (-len(phrase), phrase))


def inspect_mode(manifest: list[dict[str, Any]], prediction_path: Path) -> dict[str, Any]:
    predictions = load_jsonl(prediction_path)
    expected_ids = [str(record["id"]) for record in manifest]
    predicted_ids = [str(record.get("index", "")) for record in predictions]
    if len(set(expected_ids)) != len(expected_ids) or predicted_ids != expected_ids:
        raise RuntimeError(
            f"Prediction IDs/order mismatch for {prediction_path}: "
            f"expected={len(expected_ids)} actual={len(predicted_ids)}"
        )
    rows = []
    for record in predictions:
        prediction = str(record.get("prediction", "")).strip()
        rows.append(
            {
                "id": str(record["index"]),
                "prediction": prediction,
                "empty": not bool(prediction),
                "repeated_cjk_6grams": repeated_cjk_phrases(prediction),
            }
        )
    try:
        import sacrebleu

        refs = [str(record.get("target_text") or record.get("ref") or "") for record in manifest]
        bleu = float(sacrebleu.corpus_bleu(
            [row["prediction"] for row in rows], [refs], tokenize="zh"
        ).score)
        chrf = float(sacrebleu.corpus_chrf(
            [row["prediction"] for row in rows], [refs]
        ).score)
    except Exception as exc:
        raise RuntimeError(f"Sanity metric calculation failed: {exc}") from exc
    return {
        "prediction_file": str(prediction_path),
        "samples": len(rows),
        "empty_predictions": sum(row["empty"] for row in rows),
        "samples_with_repeated_cjk_6grams": sum(bool(row["repeated_cjk_6grams"]) for row in rows),
        "BLEU": bleu,
        "chrF": chrf,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-jsonl", required=True, type=Path)
    parser.add_argument("--single-turn-dir", required=True, type=Path)
    parser.add_argument("--chunked-dir", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()

    manifest = load_jsonl(args.manifest_jsonl)
    if not manifest:
        raise RuntimeError("Sanity manifest is empty.")
    report = {
        "manifest": str(args.manifest_jsonl),
        "samples": len(manifest),
        "single_turn": inspect_mode(manifest, args.single_turn_dir / "instances.omnisteval.jsonl"),
        "chunked_streaming": inspect_mode(manifest, args.chunked_dir / "instances.omnisteval.jsonl"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

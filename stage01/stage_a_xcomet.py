"""Prepare and join Stage A inputs for the pinned one-NPU XCOMET-XL scorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage01.sft_v2_eval import BASE, CANDIDATES, SPLIT_SIZES, _provenance, _snapshot


WEIGHTS_SHA = "b644a48a1163ca7f8d3bcf237816eea7ecf368ecdbd6eb16ea27fef218fcd716"
PROTOCOL = "stage1_xcomet_xl_smoke_20261210_r1/npu/batch2"


def _rows(report: dict, arms: tuple[str, ...]):
    for split in SPLIT_SIZES:
        for arm in arms:
            for evidence in report["splits"][split]["arms"][arm]["per_utterance"]:
                keys = {"split": split, "arm": arm, "id": evidence["id"],
                        "evidence_sha256": evidence["evidence_sha256"]}
                yield keys, {"id": f"{split}/{arm}/{evidence['id']}", "src": evidence["source"],
                             "mt": evidence["prediction"], "ref": evidence["reference"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "collect"))
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    report, evaluation = _snapshot(args.evaluation)
    if report["schema"] != "sft-v2-evaluation-v1" or report["confirm50_opened"] is not False:
        raise ValueError("The input must be a frozen Stage A evaluation")
    arms = (BASE, *(arm for arm in CANDIDATES if report["candidates"][arm]["automatic_pass"]))
    if args.review:
        review, _ = _snapshot(args.review)
        if review["schema"] != "sft-v2-review-v1" or review["evaluation"]["sha256"] != evaluation["sha256"]:
            raise ValueError("Human-review input does not match Stage A evaluation")
        arms = (BASE, *review["human_screen_passes"])
    rows = list(_rows(report, arms))
    payload = "".join(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n" for _, data in rows).encode()
    input_path = args.score_dir / "input.jsonl"
    if args.mode == "prepare":
        args.score_dir.mkdir()
        with input_path.open("xb") as handle:
            handle.write(payload)
        return

    summary, _ = _snapshot(args.score_dir / "summary.json")
    scores, _ = _snapshot(args.score_dir / "scores.json")
    weights = _provenance(args.checkpoint)
    ids = [data["id"] for _, data in rows]
    if (input_path.read_bytes() != payload or summary["input_sha256"] != _provenance(input_path)["sha256"]
            or Path(summary["checkpoint"]).resolve() != args.checkpoint.resolve()
            or weights["sha256"] != WEIGHTS_SHA or summary["device"] != "npu"
            or summary["ids"] != ids or set(scores) != set(ids)):
        raise ValueError("XCOMET scoring provenance mismatch")
    card = {"evaluation_sha256": evaluation["sha256"], "model": "Unbabel/XCOMET-XL",
            "aggregation": "utterance_arithmetic_mean", "protocol_version": PROTOCOL, "weights": weights,
            "rows": [dict(keys, **scores[data["id"]]) for keys, data in rows]}
    with (args.score_dir / "xcomet.json").open("x", encoding="utf-8") as handle:
        json.dump(card, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()

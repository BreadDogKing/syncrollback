"""Keep smoke diagnostics distinct from matched gold-prefix and quality estimates."""

import json
from collections import Counter
from pathlib import Path

from stage01.prompt_diagnostic import _score_mode
from stage01.verify_smoke_960ms import read_jsonl, verify_turn_grid


ROOT = Path(__file__).resolve().parent


def measure(records, predictions, audits):
    ids = [record["id"] for record in records]
    if [row["index"] for row in predictions] != ids:
        raise ValueError("Incomplete prediction ledger")
    verify_turn_grid(records, audits)
    role_counts = {}
    cursor = 0
    for record in records:
        for index, expected in enumerate(record["turns"]):
            actual = audits[cursor]
            cursor += 1
            position = "final" if index == len(record["turns"]) - 1 else "nonfinal"
            role = "write" if expected["target_text"].strip() else "wait"
            group = role_counts.setdefault(f"{position}_{role}", Counter())
            group["turns"] += 1
            group["content_written"] += bool(actual["accepted_text"].strip())
            group["immediate_eos"] += (actual["stop_reason"] == "eos" and actual["raw_draft_tokens"] == 0)
            group["non_eos_stop"] += actual["stop_reason"] != "eos"
    return {"metrics_no_promotion": _score_mode(records, predictions), "roles": role_counts}


def main():
    records = read_jsonl(ROOT / "dev_from_train.jsonl")
    run = ROOT / "npu_run"
    verified = json.loads((run / "readback_verified.json").read_text(encoding="utf-8"))
    if verified["scope"] != "hardware_smoke_only" or verified["protocol_frozen"] is not False:
        raise ValueError("Hardware smoke verifier mismatch")
    report = {"scope": "free_running_one_step_smoke_not_quality_or_gold_prefix",
              "final_eos_pass": verified["final_eos_pass"], "arms": {}}
    for name in ("base", "readback"):
        predictions = read_jsonl(run / name / "instances.omnisteval.jsonl")
        audits = read_jsonl(run / name / "turn_audit.jsonl")
        report["arms"][name] = measure(records, predictions, audits)
    with (ROOT / "readback_diagnostics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

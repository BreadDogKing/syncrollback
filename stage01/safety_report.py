"""Bind explicit semantic judgments to frozen trajectories. Never issues training decisions."""
from __future__ import annotations

import argparse
from pathlib import Path

from stage01.paired_common import ARMS, publish, read, require
from stage01.paired_safety import MILESTONES, STEP0, check_turns, score, snapshot, source_cases


def lock(root, approval, arm, step, judgments_sha):
    cases = source_cases(root, approval)
    if arm == "base":
        require(step == 0, "Expected step zero")
        folder, name, checkpoint = root, "baseline", STEP0
    else:
        require(arm in ARMS and step in MILESTONES, "Invalid monitor point")
        folder, name = root/f"gate_{step}", arm
        checkpoint = snapshot(root, arm, step)
        ready, _ = read(folder/f"{arm}.ready")
        require(ready["checkpoint"] == checkpoint and ready["step"] == step and ready["arm"] == arm,
                "Wrong checkpoint arrival")
    report, unscored = read(folder/f"{name}.unscored.json")
    judgments, _ = read(folder/f"{name}.judgments.json", judgments_sha)
    valid = {k for k, (_, a) in cases.items() if a is not None}
    require(judgments["unscored"] == unscored and set(judgments["cases"]) == valid
            and judgments["reviewer"].strip() and judgments["method"].strip()
            and judgments["exposure"].strip(), "Incomplete or stale judgments")
    for key in valid:
        row = judgments["cases"][key]
        require(set(row) == {"early", "wrong", "first_complete", "reason"} and row["reason"].strip(),
                "Missing reason or attempted mechanical override")
        report["cases"][key].update(row)
    check_turns(root, folder/f"{name}.turns", report)
    totals = score(report, cases, approval, arm, step, checkpoint, root=root)
    report.update(judgments_sha256=judgments_sha, unscored_sha256=unscored,
                  semantic_denominator=len(valid), mechanical_denominator=len(cases), totals=totals)
    return totals, publish(folder/f"{name}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--approval-sha", required=True)
    parser.add_argument("--arm", choices=["base", *ARMS], required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--judgments-sha", required=True)
    args = parser.parse_args()
    print(lock(args.root, args.approval_sha, args.arm, args.step, args.judgments_sha))

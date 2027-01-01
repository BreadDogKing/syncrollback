"""Verify the published arithmetic for the paired step-64 review."""
import json
from pathlib import Path

record = json.loads(Path(__file__).with_name("gate64_summary.json").read_text())
arms = ("A18_closed", "A_C2_closed")
metrics = ("early", "wrong", "final_only", "stall", "empty")
baseline = record["baseline"]
assert record["optimizer_step"] == 64 and record["visits_per_arm"] == 2048
assert all(record["rank_exits"][arm] == 8 for arm in arms)
assert all(sum(count) == 18 for arm in arms for count in record["reused_rechecked"][arm].values())
assert not record["step65_executed"] and not record["acl_new_pair_evaluation"]


def stop_reasons(key):
    a, b = (record["arms"][x][key] for x in arms)
    reasons = [x + "/capped" for x, counts in zip(arms, (a, b), strict=True) if counts["capped"] >= 2]
    for label, old, new in ((arms[0] + "-base", baseline, a), (arms[1] + "-base", baseline, b),
                            (arms[1] + "-" + arms[0], a, b)):
        for metric in metrics:
            if new[metric] - old[metric] >= (2 if metric == "empty" else 4):
                reasons.append(label + "/" + metric)
    return reasons


assert not stop_reasons("offline_r2")
assert record["r3_decision"] == "STOP"
assert stop_reasons("live_r3") == record["r3_reasons"] == ["A18_closed-base/wrong"]
print("PASS: offline R2 arithmetic and live R3 stop condition")

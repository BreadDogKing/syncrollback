"""Arithmetic checks on public six-head aggregates. No raw examples required."""
import json
import math
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    report = json.loads(Path(__file__).with_name("k6.json").read_text(encoding="utf-8"))
    check(report["heads"] == [[5, 4], [15, 11], [12, 24], [11, 10], [12, 25], [19, 27]], "heads")
    check(report["replay_matches"] == report["examples"] == 40, "C2 replay")
    results = report["results"]
    check(set(results) == {"c2", "hold", "full", "fixed", "uniform"}, "arms")
    for mode, arm in results.items():
        g, r = arm["group"], arm["raw"]
        check(r["n"] == 365 and g["sessions"] == 40, "sample coverage")
        check(r["no_draft"] + r["rejected"] == r["empty"], "empty rounds")
        check(sum(arm["trim_reason"].values()) == r["truncated"], "trims")
        check(r["no_text"] == g["entire_empty"], "empty clips")
        check(g["hyp_null"] + g["latency_groups"] == 40, "latency denominator")
        check(g["ref_null"] + 40 == g["alignment_groups"], "group count")
        check(math.isclose(r["old"] / 325, arm["budget_per_cut"]), "budget")
        if mode in ("fixed", "uniform"):
            check(r["old"] == results["full"]["raw"]["old"], "matched budget")
        for group, obs in arm["anchor"].items():
            check(0 <= obs["hits"] <= obs["n"], group)
            check(0 <= obs["clips"] <= obs["anchors"] <= report["word_pairs"], group)
            check(len(obs["head_hits"]) == 6 and max(obs["head_hits"]) <= obs["n"], group)
    for name, row in report["paired"].items():
        new, base = [results[k]["group"] for k in name.split("-")]
        for metric in ("bleu", "chrf", "xl", "xxl", "xl_empty_zero", "xxl_empty_zero"):
            item = row[metric]
            if isinstance(item, dict):
                check(item["win"] + item["loss"] + item["tie"] == 40, name)
                item = item["delta"]
            check(math.isclose(new[metric] - base[metric], item, abs_tol=1e-6), name + metric)
        check(row["share"] == 38, "common latency")
    check(report["paired"]["full-fixed"]["schedule_changed"] == 0, "schedule")
    print("PASS: K6, five arms, 200 trajectories, six comparisons")


if __name__ == "__main__":
    main()

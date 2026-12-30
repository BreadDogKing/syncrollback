"""Validate the published aggregate snapshot with the Python standard library."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name, *keys):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {tuple(row[key] for key in keys): row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"duplicate key in {name}")
    return index


def equal(actual, expected):
    if not math.isclose(float(actual), float(expected), abs_tol=1e-6):
        raise ValueError(f"{actual} != {expected}")


def check(condition, label):
    if not condition:
        raise ValueError(label)


def verify_sessions(full, effects):
    sessions = load("talks.csv", "arm", "split", "session")
    equal(len(sessions), 333)
    for (arm, split), summary in full.items():
        rows = [v for (a, s, _), v in sessions.items() if (a, s) == (arm, split)]
        equal(len(rows), summary["talks"])
        equal(sum(int(v["refs"]) for v in rows), summary["references"])
        for field in ("turns", "trims", "empty_cap9", "punct_only", "punct_closes_open",
                      "empty_final", "empty_carry", "empty_regular", "other_nonbody", "body"):
            equal(sum(int(v[field]) for v in rows), summary[field])
        equal(sum(int(v["empty_token"]) for v in rows), summary["empty_turns"])
        equal(max(int(v["max_empty_run"]) for v in rows), summary["max_empty_run"])
        equal(max(float(v["gap_s"]) for v in rows), summary["max_gap_s"])
        for v in rows:
            equal(v["refs"], sessions["original_r0", split, v["session"]]["refs"])
            for prefix, n in (("", "turns"), ("gap_", "gap_rounds")):
                equal(v[prefix + "empty_token"], sum(int(v[prefix + k]) for k in
                      ("empty_cap9", "empty_final", "empty_carry", "empty_regular")))
                equal(v[n], sum(int(v[prefix + k]) for k in
                      ("empty_token", "punct_only", "body", "other_nonbody")))
                check(int(v[prefix + "punct_closes_open"]) <= int(v[prefix + "punct_only"]), "punctuation")
                check(int(v[prefix + "max_empty_run"]) <= int(v[prefix + "empty_token"]), "empty run")
            equal(v["gap_body"], 0)
            check(0 <= int(v["gap_trims"]) <= int(v["trims"]), "window count")
            if not v["groups"]:
                check(summary["graded"] == "False", "missing session")
                continue
            equal(int(v["hyp_null"]) + int(v["latency_n"]), v["comet_n"])
            equal(int(v["ref_null"]) + int(v["comet_n"]), v["groups"])
        if summary["graded"] == "True":
            for field in ("groups", "comet_n", "latency_n", "ref_null", "hyp_null"):
                equal(sum(int(v[field]) for v in rows), summary[field])
            for m in ("xl", "xxl"):
                for suffix, key in (("_sum", m), ("_zero_sum", m + "_empty_zero")):
                    equal(sum(float(v[m + suffix]) for v in rows) / int(summary["comet_n"]), summary[key])
            equal(sum(float(v["laal_sum"]) for v in rows) / int(summary["latency_n"]), summary["laal_ms"])

    for split, audit in effects["open500_sensitivity"].items():
        target = "a18_open_500_c2"
        rows = [v for (a, s, _), v in sessions.items() if (a, s) == (target, split)]
        equal(sum(float(v["xxl_sum"]) / int(v["comet_n"]) >
                  float(sessions["original_r0", split, v["session"]]["xxl_sum"]) /
                  int(sessions["original_r0", split, v["session"]]["comet_n"]) for v in rows),
              audit["positive_talks"])
        for base in ("original_r0", "original_c2"):
            prefix = "vs_" + base + "_"
            pair = effects["common_pairs"][base][split]
            for k, value in pair.items():
                if k.endswith("_delta"):
                    equal(pair[k + "_sum"] / pair["groups"], value)
                else:
                    equal(sum(float(v[prefix + k]) for v in rows), value)
            for v in rows:
                check(int(v[prefix + "groups"]) <= int(v[prefix + "reference_atoms"]) <= int(v["refs"]),
                      "common coverage")
                for metric in ("xl", "xxl", "laal"):
                    equal(sum(int(v[prefix + metric + "_" + k]) for k in ("wins", "losses", "ties")),
                          v[prefix + "groups"])
            if base == "original_r0":
                common = audit["common_nonempty"]
                for key in ("groups", "reference_atoms", "xxl_delta", "xl_delta"):
                    equal(common[key], pair[key])
                equal(common["laal_ms_delta"], pair["laal_delta"])
                for key in ("wins", "losses", "ties"):
                    equal(common[key], pair["xxl_" + key])
        for key, delta in effects["direct_open500_vs_original_c2"][split].items():
            if key.endswith("_paired_95"):
                check(len(delta) == 2 and delta[0] <= delta[1], key)
                continue
            field = "max_gap_s" if key == "max_gap_ms" else key
            diff = float(full[target, split][field]) - float(full["original_c2", split][field])
            equal(diff * (1000 if key == "max_gap_ms" else 1), delta)

    tail = effects["open500_sensitivity"]["mustc_test"]["exploratory_tail"]
    delta = 0
    for arm, name, sign in (("a18_open_500_c2", "open500", 1), ("original_r0", "original", -1)):
        v = sessions[arm, "mustc_test", tail["session"]]
        equal(v["tail_refs"], tail["reference_atoms"])
        equal(v["tail_unmatched"], tail[name + "_null"])
        if sign == 1:
            check(v["gap_kind"] == "tail", "tail phase")
            equal(v["gap_s"], tail["seconds"])
            equal(v["gap_empty_cap9"], 20)
            equal(v["gap_empty_token"], 189)
            equal(v["gap_punct_only"], 0)
        other = [r for (a, s, i), r in sessions.items()
                 if a == arm and s == "mustc_test" and i != tail["session"]]
        delta += sign * sum(float(r["xxl_sum"]) for r in other) / sum(int(r["comet_n"]) for r in other)
    equal(delta, tail["excluding_talk_delta"])
    start = max((v for (a, s, _), v in sessions.items() if a == "a18_open_128_c2" and s == "mustc_test"),
                key=lambda v: float(v["gap_s"]))
    check(start["gap_kind"] == "initial", "initial phase")
    equal(start["gap_s"], 191.04)
    equal(start["gap_empty_cap9"], 22)
    equal(start["gap_empty_token"], 198)
    equal(start["gap_punct_only"], 0)


def main():
    effects = json.loads((ROOT / "effects.json").read_text(encoding="utf-8"))
    full = load("full.csv", "arm", "split")
    graded = set(effects["graded"])
    pending = set(effects["pending"])
    check(len(graded) == 6 and len(pending) == 3 and not graded & pending, "scoring stage")
    sizes = {"mustc_test": (27, 2841, 18428, 140514),
             "acl60_dev": (5, 468, 3588, 33856), "acl60_test": (5, 416, 3553, 34681)}
    equal(len(full), 27)
    equal(sum(int(row["talks"]) for row in full.values()), 333)
    for split, (talks, refs, turns, old) in sizes.items():
        base = full["original_r0", split]
        for arm in graded | pending:
            row = full[arm, split]
            equal(row["talks"], talks)
            equal(row["references"], refs)
            equal(row["turns"], turns)
            equal(row["old"], old if arm.endswith("_c2") else 0)
            equal(row["cap"], 0)
            equal(row["empty_talks"], 0)
            check(float(row["rtf"]) > 1, "RTF")
            check(0 <= int(row["talks_gap_30"]) <= int(row["talks_gap_5"]) <= talks, "gap counts")
            check((row["graded"] == "True") == (arm in graded), "score state")
            if arm in pending:
                check(not any(row[k] for k in ("groups", "xl", "xxl", "latency_n")), "pending scores")
                continue
            equal(row["groups"], int(row["comet_n"]) + int(row["ref_null"]))
            equal(row["comet_n"], int(row["latency_n"]) + int(row["hyp_null"]))
            equal(refs, int(row["matched_reference_atoms"]) + int(row["hyp_null"]))
            if arm == "original_r0":
                continue
            for key, change in effects["paired_vs_original_r0"][arm][split].items():
                if key == "max_gap_ms":
                    equal((float(row["max_gap_s"]) - float(base["max_gap_s"])) * 1000, change)
                elif key.endswith("_paired_95"):
                    check(len(change) == 2 and change[0] <= change[1], "CI endpoints")
                else:
                    equal(float(row[key]) - float(base[key]), change)
        audit = effects["open500_sensitivity"][split]
        check(audit["full"] == effects["paired_vs_original_r0"]["a18_open_500_c2"][split], "paired delta")
        common = audit["common_nonempty"]
        equal(common["groups"], sum(common[k] for k in ("wins", "losses", "ties")))
        check(common["groups"] <= common["reference_atoms"] <= refs, "subset")
        for label, arm in [("original", "original_r0"), ("open500", "a18_open_500_c2")]:
            row = full[arm, split]
            data = audit[label]
            equal(data["groups"], row["comet_n"])
            equal(data["empty"], row["hyp_null"])
            equal(data["xxl"], row["xxl"])
            ratio = data["empty"] / data["groups"]
            equal(data["nonempty"] * (1 - ratio), row["xxl_empty_zero"])
            equal(float(row["xxl_empty_zero"]) + 100 * ratio, data["perfect_empty_sensitivity"])
    verify_sessions(full, effects)
    clips = load("clips.csv", "arm", "step", "policy")
    teacher = load("teacher.csv", "arm", "step", "stratum")
    dev = load("dev30.csv", "arm", "step", "mode")
    equal(len(clips), 32)
    equal(len(teacher), 224)
    equal(len(dev), 32)
    ratings = 0
    for arm in ("A0_closed", "A0_open", "A18_closed", "A18_open"):
        for step in ("64", "128", "250", "500"):
            for mode in ("adaptive", "fixed"):
                row = clips[arm, step, mode]
                equal(row["n"], 40)
                equal(float(row["xl"]) - float(row["empty_xl_sum"]) / 40, row["xl_empty_zero"])
                equal(row["turns"], 365)
                equal(row["old"], 3170 if mode == "adaptive" else (5850 if arm.startswith("A18") else 0))
                equal(int(row["latency_n"]) + int(row["empty_clips"]), 40)
            equal(sum(int(teacher[arm, step, k + "/all"]["turns"]) for k in ("seen", "unseen")), 7901)
            et = teacher[arm, step, "unseen/ET"]
            equal(et["turns"], 525)
            equal(int(et["false_eos_count"]) / 525, et["false_eos_rate"])
            for mode in ("free", "wait"):
                equal(dev[arm, step, mode]["n"], 30)
            ratings += int(dev[arm, step, "free"]["new_ratings_both_modes"])
    equal(ratings, 622)
    history = load("history.csv", "condition")
    equal(len(history), 163)
    equal(sum(int(row["sessions"]) for row in history.values()), 5842)
    print("PASS: 333 streams, 18 graded splits, 16 checkpoints, 163 historical conditions")


if __name__ == "__main__":
    main()

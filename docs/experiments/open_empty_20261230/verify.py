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
                check(not any(list(row.values())[list(row).index("groups"):]), "pending scores")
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
    equal(len(history), 155)
    equal(sum(int(row["sessions"]) for row in history.values()), 5562)
    print("PASS: 333 streams, 18 graded splits, 16 checkpoints, 155 historical conditions")


if __name__ == "__main__":
    main()

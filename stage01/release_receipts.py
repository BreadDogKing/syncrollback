"""Fail closed on altered replay inputs, incomplete Cartesian products, and greedy drift."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PINS = {
    "dev": "3851e897f51099c636d6032fd782890352e0932234ca1c03f78e16df53ddedf8",
    "scores": "26123dd6615e5b05ea0d98677dd2abd403b8b470dc3988013a2ad3662e70938b",
    "old18": "7e54edb788cba27f79a1d3f3388b5c2196f0f249c1550153b78a8337749f4c60",
    "old0": "8a3888f1a13bf47873c3a6f0e37e03b2607d3cdea6f7a831e4ec78dfe487e445",
}
CHECKPOINT = "1efea1e71a0326430945e33d952e34422b02e7bd1d74e108600aae5d3bd7f9b4"
ARCHIVE = "36fec914f45a2b79bf75a1eb59cc318d1549d0721a2bf912a047ca2ad258899c"
EOS = 151645


def load_inputs(paths):
    rows = {}
    for key, expected in PINS.items():
        blob = Path(paths[key]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"Unpinned release input: {key}")
        rows[key] = list(map(json.loads, blob.splitlines()))
    return rows


def expected_turns(rows):
    dev = {r["case"]: r for r in rows["dev"]}
    valid = {x["case"] for x in rows["scores"] if x["valid"] is True}
    if (len(dev) != len(rows["dev"]) or len(dev) != 32 or len(valid) != 30
            or set(dev)-valid != {"T18", "T22"}):
        raise ValueError("Incorrect development case set")
    expected = {}
    for arm in (0, 18):
        old = {}
        for t in rows[f"old{arm}"]:
            key = (t["case"], t["turn_idx"])
            if key in old:
                raise ValueError("Duplicate frozen turn")
            old[key] = t
        for c, r in dev.items():
            for i in range((r["samples"]+15359)//15360):
                t = old.pop((c, i), None)
                if (t is None or t["utt_id"] != r["id"] or t["new_start_sample"] != i*15360
                        or t["end_sample"] != min((i+1)*15360, r["samples"])
                        or t["actual_resubmitted_old_frames"] != (arm if i else 0)
                        or t["stop_reason"] != "eos" or t["raw_draft_ids"] != t["accepted_ids"]):
                    raise ValueError(f"Missing or invalid frozen turn {arm}/{c}/{i}")
                if c in valid:
                    expected[c, arm, i] = t
        if old:
            raise ValueError("Unexpected frozen turn")
    if len(expected) != 466:
        raise ValueError("Expected 466 original decisions")
    return expected


def check_choice(actual, t):
    target = t["accepted_ids"][0] if t["accepted_ids"] else EOS
    if (type(actual["chosen"]) is not int or actual["chosen"] != target
            or actual["stop"] is not (target == EOS)
            or actual["eos"] != t["first_step_stop_prob"]):
        raise ValueError("First choice or frozen EOS probability mismatch")


def validate(rows, probes):
    expected = expected_turns(rows)
    pending = {(c, arm, i, route) for c, arm, i in expected for route in (0, 18)}
    matched = 0
    for row in probes:
        c, arm, i, route = (row[k] for k in ("case", "history", "turn", "route"))
        key = (c, arm, i, route)
        if any(type(v) is not int for v in (arm, i, route)) or key not in pending:
            raise ValueError(f"Unexpected or duplicate decision {key}")
        pending.remove(key)
        t = expected[c, arm, i]
        if row["final"] is not t["is_final_turn"]:
            raise ValueError("Endpoint mismatch")
        if arm == route:
            check_choice(row["current"], t)
            if row["choice_match"] is not True or row["p_error"] != 0:
                raise ValueError("Inconsistent first-step receipt")
            matched += 1
    if pending or matched != 466:
        raise ValueError(f"Missing decisions: {len(pending)}, matched {matched}/466")
    return dict(original=matched, switched=matched, cases=30, choice_match=matched, max_stop_error=0)


def verify_archive(paths, probe_path):
    raw = Path(probe_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("Archived probe hash differs")
    return validate(load_inputs(paths), map(json.loads, raw.splitlines()))

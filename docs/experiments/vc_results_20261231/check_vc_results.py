#!/usr/bin/env python3
"""Offline stdlib-only verifier for docs/experiments/vc_results_20261231/.

Validates arithmetic consistency between per-talk / per-clip detail tables and
all published summaries, comparisons, EOS R2 diagnostics, BodyRecovery tables,
published file SHA-256 receipts, and sanitization invariants.
No external packages and no cluster runs/* access required.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(cond: bool, label: str) -> None:
    if not cond:
        raise ValueError(f"Check failed: {label}")


def close(actual: float, expected: float, label: str, tol: float = 1e-6) -> None:
    if not math.isclose(float(actual), float(expected), abs_tol=tol, rel_tol=1e-9):
        raise ValueError(f"Mismatch [{label}]: actual={actual} vs expected={expected}")


def read_csv(name: str) -> list[dict[str, str]]:
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


INDEPENDENT_CI_KEYS = (
    "xl_raw_paired_95",
    "xl_empty_zero_paired_95",
    "xl_nonbody_zero_ref_weighted_paired_95",
    "xxl_raw_paired_95",
    "xxl_empty_zero_paired_95",
    "xxl_nonbody_zero_ref_weighted_paired_95",
    "laal_ms_paired_95",
)


def _check_ci_record(rec: dict, label: str, rows_a: list[dict[str, str]] | None = None, rows_b: list[dict[str, str]] | None = None) -> None:
    for k in INDEPENDENT_CI_KEYS:
        check(k in rec, f"missing CI key {k} in {label}")
        bounds = rec[k]
        check(isinstance(bounds, list) and len(bounds) == 2, f"invalid CI shape {k} in {label}")
        lo, hi = float(bounds[0]), float(bounds[1])
        check(math.isfinite(lo) and math.isfinite(hi) and lo <= hi + 1e-12, f"invalid CI bounds {k} in {label}")
    for m in ("xl", "xxl"):
        if f"{m}_paired_95" in rec:
            for a, b in zip(rec[f"{m}_paired_95"], rec[f"{m}_raw_paired_95"]):
                close(a, b, f"{label} legacy {m}_paired_95 vs raw")
    if RECOMPUTE_BOOTSTRAP and rows_a is not None and rows_b is not None:
        import numpy as np
        ma = {r["talk_id"]: r for r in rows_a}
        mb = {r["talk_id"]: r for r in rows_b}
        check(set(ma) == set(mb), f"{label} talk_id set mismatch")
        ids = sorted(ma)
        draws = np.random.default_rng(20261229).integers(len(ids), size=(10000, len(ids)))
        specs = [
            ("xl_raw_paired_95", "xl_sum", "comet_n"),
            ("xl_empty_zero_paired_95", "xl_zero_sum", "comet_n"),
            ("xl_nonbody_zero_ref_weighted_paired_95", "xl_nb0_rw_num", "ref_chars_total"),
            ("xxl_raw_paired_95", "xxl_sum", "comet_n"),
            ("xxl_empty_zero_paired_95", "xxl_zero_sum", "comet_n"),
            ("xxl_nonbody_zero_ref_weighted_paired_95", "xxl_nb0_rw_num", "ref_chars_total"),
            ("laal_ms_paired_95", "laal_sum", "latency_n"),
        ]
        for ci_key, num_col, den_col in specs:
            na = np.array([float(ma[i][num_col]) for i in ids])
            da = np.array([float(ma[i][den_col]) for i in ids])
            nb = np.array([float(mb[i][num_col]) for i in ids])
            db = np.array([float(mb[i][den_col]) for i in ids])
            diff = na[draws].sum(1) / da[draws].sum(1) - nb[draws].sum(1) / db[draws].sum(1)
            exp = np.quantile(diff, [0.025, 0.975]).tolist()
            for a, b in zip(rec[ci_key], exp):
                close(a, b, f"{label} {ci_key}", tol=1e-6)


def verify_fulltalk() -> int:
    summary_rows = read_csv("fulltalk_summary.csv")
    per_talk_rows = read_csv("fulltalk_per_talk.csv")
    check(len(summary_rows) == 27, f"fulltalk_summary rows={len(summary_rows)}")
    check(len(per_talk_rows) == 333, f"fulltalk_per_talk rows={len(per_talk_rows)}")

    by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in per_talk_rows:
        by_key[(r["arm"], r["split"])].append(r)

    summary_idx = {}
    for s in summary_rows:
        key = (s["arm"], s["split"])
        summary_idx[key] = s
        rows = by_key[key]
        expected_talks = 27 if s["split"] == "mustc_test" else 5
        check(len(rows) == expected_talks, f"{key} talk count={len(rows)}")
        close(sum(int(r["references"]) for r in rows), s["references"], f"{key} references")
        close(sum(int(r["turns"]) for r in rows), s["turns"], f"{key} turns")
        close(sum(int(r["empty_turns"]) for r in rows), s["empty_turns"], f"{key} empty_turns")
        close(sum(int(r["old"]) for r in rows), s["old"], f"{key} old")
        close(sum(int(r["trims"]) for r in rows), s["trims"], f"{key} trims")
        close(sum(int(r["groups"]) for r in rows), s["groups"], f"{key} groups")
        cn = sum(int(r["comet_n"]) for r in rows)
        ln = sum(int(r["latency_n"]) for r in rows)
        rc = sum(int(r["ref_chars_total"]) for r in rows)
        close(cn, s["comet_n"], f"{key} comet_n")
        close(ln, s["latency_n"], f"{key} latency_n")
        close(sum(int(r["hyp_null"]) for r in rows) + ln, cn, f"{key} hyp_null+latency_n")
        close(sum(int(r["ref_null"]) for r in rows) + cn, s["groups"], f"{key} ref_null+comet_n")
        close(max(float(r["max_gap_ms"]) for r in rows), s["max_gap_ms"], f"{key} max_gap_ms")
        close(sum(float(r["laal_sum"]) for r in rows) / ln, s["laal_ms"], f"{key} laal_ms")
        close(sum(float(r["al_sum"]) for r in rows) / ln, s["al_ms"], f"{key} al_ms")
        close(sum(float(r["xl_sum"]) for r in rows) / cn, s["xl"], f"{key} xl")
        close(sum(float(r["xxl_sum"]) for r in rows) / cn, s["xxl"], f"{key} xxl")
        close(sum(float(r["xl_zero_sum"]) for r in rows) / cn, s["xl_empty_zero"], f"{key} xl0")
        close(sum(float(r["xxl_zero_sum"]) for r in rows) / cn, s["xxl_empty_zero"], f"{key} xxl0")
        close(sum(float(r["xl_nb0_sum"]) for r in rows) / cn, s["xl_nonbody_zero"], f"{key} xl_nb0")
        close(sum(float(r["xxl_nb0_sum"]) for r in rows) / cn, s["xxl_nonbody_zero"], f"{key} xxl_nb0")
        close(sum(float(r["xl_rw_num"]) for r in rows) / rc, s["xl_ref_weighted"], f"{key} xl_rw")
        close(sum(float(r["xxl_rw_num"]) for r in rows) / rc, s["xxl_ref_weighted"], f"{key} xxl_rw")
        close(sum(float(r["xl_nb0_rw_num"]) for r in rows) / rc, s["xl_nonbody_zero_ref_weighted"], f"{key} xl_nb0_rw")
        close(sum(float(r["xxl_nb0_rw_num"]) for r in rows) / rc, s["xxl_nonbody_zero_ref_weighted"], f"{key} xxl_nb0_rw")

    # Verify fulltalk_comparisons.json deltas & independent CIs against fulltalk_summary.csv / fulltalk_per_talk.csv
    ft_comp_all = read_json("fulltalk_comparisons.json")
    comps = ft_comp_all["co_fulltalk_20261231_r1"]
    check(len(comps) == 12, f"co_fulltalk comparison pairs={len(comps)}")
    for group_name, group_pairs in ft_comp_all.items():
        for pair_key, by_split in group_pairs.items():
            new_arm, base_arm = pair_key.split(" - ")
            for split, metrics in by_split.items():
                if group_name == "co_fulltalk_20261231_r1":
                    a = summary_idx[(new_arm, split)]
                    b = summary_idx[(base_arm, split)]
                    for k in (
                        "bleu",
                        "chrf",
                        "xl",
                        "xxl",
                        "xl_empty_zero",
                        "xxl_empty_zero",
                        "xl_nonbody_zero",
                        "xxl_nonbody_zero",
                        "xl_nonbody_zero_ref_weighted",
                        "xxl_nonbody_zero_ref_weighted",
                        "laal_ms",
                        "max_gap_ms",
                        "old",
                    ):
                        close(float(a[k]) - float(b[k]), metrics[k], f"comp {pair_key} {split} {k}")
                _check_ci_record(metrics, f"fulltalk/{group_name}/{pair_key}/{split}", by_key[(new_arm, split)], by_key[(base_arm, split)])
    return len(per_talk_rows)


def verify_dev_2x2() -> int:
    summary_rows = read_csv("dev_2x2_summary.csv")
    per_talk_rows = read_csv("dev_2x2_per_talk.csv")
    check(len(summary_rows) == 8, f"dev_2x2_summary rows={len(summary_rows)}")
    check(len(per_talk_rows) == 40, f"dev_2x2_per_talk rows={len(per_talk_rows)}")

    by_arm: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in per_talk_rows:
        by_arm[r["arm"]].append(r)

    for s in summary_rows:
        arm = s["arm"]
        rows = by_arm[arm]
        check(len(rows) == 5, f"dev_2x2 {arm} talk count={len(rows)}")
        cn = sum(int(r["comet_n"]) for r in rows)
        ln = sum(int(r["latency_n"]) for r in rows)
        rc = sum(int(r["ref_chars_total"]) for r in rows)
        close(sum(int(r["turns"]) for r in rows), s["turns"], f"dev_2x2 {arm} turns")
        close(sum(int(r["empty_turns"]) for r in rows), s["empty_turns"], f"dev_2x2 {arm} empty_turns")
        close(max(float(r["max_gap_ms"]) for r in rows), s["max_gap_ms"], f"dev_2x2 {arm} max_gap_ms")
        close(sum(float(r["laal_sum"]) for r in rows) / ln, s["laal_ms"], f"dev_2x2 {arm} laal_ms")
        close(sum(float(r["xl_zero_sum"]) for r in rows) / cn, s["xl_empty_zero"], f"dev_2x2 {arm} xl0")
        close(sum(float(r["xxl_zero_sum"]) for r in rows) / cn, s["xxl_empty_zero"], f"dev_2x2 {arm} xxl0")
        close(sum(float(r["xxl_nb0_rw_num"]) for r in rows) / rc, s["xxl_nonbody_zero_ref_weighted"], f"dev_2x2 {arm} xxl_nb0_rw")

    ft_acl: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in read_csv("fulltalk_per_talk.csv"):
        if r["split"] == "acl60_dev":
            ft_acl[r["arm"]].append(r)
    d2_comp = read_json("dev_2x2_comparisons.json")
    for group_name, group_pairs in d2_comp.items():
        for pair_key, by_split in group_pairs.items():
            new_arm, base_arm = pair_key.split(" - ")
            ra = by_arm[new_arm] if new_arm in by_arm else ft_acl[new_arm]
            rb = by_arm[base_arm] if base_arm in by_arm else ft_acl[base_arm]
            for split, rec in by_split.items():
                _check_ci_record(rec, f"dev_2x2/{group_name}/{pair_key}/{split}", ra, rb)
    return len(per_talk_rows)


def verify_k6_and_calibration() -> tuple[int, int, int]:
    budget = read_json("k6_budget_summary.json")
    ortho = read_json("k6_ortho_summary.json")
    talk_rows = read_csv("k6_budget_ortho_per_talk.csv")
    clip_rows = read_csv("k6_budget_ortho_per_clip.csv")
    check(len(talk_rows) == 65, f"k6 per_talk rows={len(talk_rows)}")
    check(len(clip_rows) == 600, f"k6 per_clip rows={len(clip_rows)}")

    summaries = {"budget": budget, "ortho": ortho}
    by_talk: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in talk_rows:
        by_talk[(r["suite"], r["label"])].append(r)

    for (suite, label), rows in by_talk.items():
        check(len(rows) == 5, f"k6 {suite}/{label} talks={len(rows)}")
        exp = summaries[suite][label]
        cn = sum(int(r["comet_n"]) for r in rows)
        rc = sum(int(r["ref_chars_total"]) for r in rows)
        close(cn, exp["common_groups"], f"k6 {suite}/{label} cg")
        close(sum(int(r["cuts"]) for r in rows), exp["cuts"], f"k6 {suite}/{label} cuts")
        close(sum(int(r["actual_old_frames"]) for r in rows), exp["actual"], f"k6 {suite}/{label} actual")
        close(sum(int(r["extended"]) for r in rows), exp["extended"], f"k6 {suite}/{label} extended")
        close(sum(int(r["truncated"]) for r in rows), exp["truncated"], f"k6 {suite}/{label} truncated")
        close(sum(int(r["hyp_null"]) for r in rows), exp["hyp_null"], f"k6 {suite}/{label} hyp_null")
        close(sum(float(r["xl_zero_sum"]) for r in rows) / cn, exp["xl_empty_zero"], f"k6 {suite}/{label} xl0")
        close(sum(float(r["xxl_zero_sum"]) for r in rows) / cn, exp["xxl_empty_zero"], f"k6 {suite}/{label} xxl0")
        close(sum(float(r["xxl_rw_num"]) for r in rows) / rc, exp["xxl_ref_weighted"], f"k6 {suite}/{label} xxl_rw")
        close(sum(float(r["xxl_nb0_rw_num"]) for r in rows) / rc, exp["xxl_nonbody_zero_ref_weighted"], f"k6 {suite}/{label} xxl_nb0_rw")

    by_clip: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in clip_rows:
        by_clip[(r["suite"], r["label"])].append(r)

    for (suite, label), rows in by_clip.items():
        check(len(rows) == 40, f"k6 {suite}/{label} clips={len(rows)}")
        exp = summaries[suite][label]
        rc = sum(int(r["ref_chars"]) for r in rows)
        close(sum(int(r["cuts"]) for r in rows), exp["cuts"], f"k6 {suite}/{label} cuts")
        close(sum(int(r["actual_old_frames"]) for r in rows), exp["actual"], f"k6 {suite}/{label} actual")
        close(sum(int(r["is_empty"]) for r in rows), exp["hyp_null"], f"k6 {suite}/{label} hyp_null")
        close(sum(float(r["xl_empty_zero"]) for r in rows) / 40, exp["xl_empty_zero"], f"k6 {suite}/{label} xl0")
        close(sum(float(r["xxl_empty_zero"]) for r in rows) / 40, exp["xxl_empty_zero"], f"k6 {suite}/{label} xxl0")
        close(sum(int(r["ref_chars"]) * float(r["xxl"]) for r in rows) / rc, exp["xxl_ref_weighted"], f"k6 {suite}/{label} xxl_rw")
        close(
            sum(int(r["ref_chars"]) * float(r["xxl_nonbody_zero"]) for r in rows) / rc,
            exp["xxl_nonbody_zero_ref_weighted"],
            f"k6 {suite}/{label} xxl_nb0_rw",
        )

    # Calibration check
    cal_sum = read_json("calibration_summary.json")
    cal_rows = read_csv("calibration_per_clip.csv")
    check(len(cal_rows) == 333, f"calibration rows={len(cal_rows)}")
    clean_by_clip = {int(r["clip"]): r for r in cal_rows if r["mode"] == "clean"}
    check(len(clean_by_clip) == 40, "clean clips == 40")
    by_mode: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in cal_rows:
        by_mode[r["mode"]].append(r)
    for mode, stats in cal_sum.items():
        rows = by_mode[mode]
        check(len(rows) == stats["n"], f"cal {mode} n")
        for model in ("xl", "xxl"):
            for field in ("fixed", "context", "realigned", "regroup"):
                vals = [
                    float(r[f"{model}_{field}"]) - float(clean_by_clip[int(r["clip"])][f"{model}_{field}"])
                    for r in rows
                ]
                avg = sum(vals) / len(vals)
                close(avg, stats[model][field], f"cal {mode} {model}.{field}", tol=1e-5)
    return len(talk_rows), len(clip_rows), len(cal_rows)


def verify_eos_r2() -> int:
    eos = read_json("eos_r2_complete.json")
    rows = read_csv("eos_r2_per_stream.csv")
    check(len(rows) == 48, f"eos_r2 streams={len(rows)}")
    agg = eos["aggregate_48_streams"]
    close(sum(int(r["precision_calls"]) for r in rows), agg["precision_calls"], "eos_r2 precision_calls")
    close(sum(int(r["old_fails"]) for r in rows), agg["old_fails"], "eos_r2 old_fails")
    close(sum(int(r["crossings"]) for r in rows), 0, "eos_r2 crossings == 0")
    close(max(float(r["max_fp32_diff"]) for r in rows), agg["max_fp32_diff"], "eos_r2 max_fp32_diff")
    close(max(float(r["max_stop_bf16_diff"]) for r in rows), agg["max_stop_bf16_diff"], "eos_r2 max_stop_bf16_diff")
    for split, sp_stats in agg["by_split"].items():
        sub = [r for r in rows if r["split"] == split]
        check(len(sub) == sp_stats["streams"], f"eos_r2 {split} streams")
        for k in ("total_turns", "body_turns", "nonbody_turns", "voiced_nonbody_turns", "active_stop_ge_05", "body_gt_stop_starved"):
            close(sum(int(r[k]) for r in sub), sp_stats[k], f"eos_r2 {split} {k}")
    rev = agg["final_turn_review_vs_original24"]
    close(sum(int(r["review_rescued_empty"]) for r in rows), rev["rescued_empty"], "eos_r2 review rescued_empty")
    close(sum(int(r["review_shorter"]) for r in rows), rev["shorter"], "eos_r2 review shorter")
    return len(rows)


def verify_body_recovery() -> tuple[int, int]:
    br = read_json("body_recovery_summary.json")
    talks = read_csv("body_recovery_per_talk.csv")
    clips = read_csv("body_recovery_per_clip.csv")
    check(len(talks) == 32, f"body_recovery per_talk rows={len(talks)}")
    check(len(clips) == 160, f"body_recovery per_clip rows={len(clips)}")

    for arm in ("co500_br24", "oo500_br24"):
        sub = [r for r in talks if r["split"] == "acl60_dev" and r["arm"] == arm]
        check(len(sub) == 5, f"br acl60_dev {arm} talks")
        exp = br["acl60_dev"][arm]
        cn = sum(int(r["comet_n"]) for r in sub)
        ln = sum(int(r["latency_n"]) for r in sub)
        rc = sum(int(r["ref_chars_total"]) for r in sub)
        close(sum(int(r["turns"]) for r in sub), exp["turns"], f"br acl60_dev {arm} turns")
        close(sum(int(r["empty_turns"]) for r in sub), exp["empty_turns"], f"br acl60_dev {arm} empty_turns")
        close(sum(int(r["overridden"]) for r in sub), exp["overridden"], f"br acl60_dev {arm} overridden")
        close(max(float(r["max_gap_ms"]) for r in sub), exp["max_gap_ms"], f"br acl60_dev {arm} max_gap_ms")
        close(sum(float(r["laal_sum"]) for r in sub) / ln, exp["laal_ms"], f"br acl60_dev {arm} laal_ms")
        close(sum(float(r["xxl_zero_sum"]) for r in sub) / cn, exp["xxl_empty_zero"], f"br acl60_dev {arm} xxl0")
        close(sum(float(r["xxl_nb0_rw_num"]) for r in sub) / rc, exp["xxl_nonbody_zero_ref_weighted"], f"br acl60_dev {arm} xxl_nb0_rw")

    for arm, exp in br["mustc_dev_3"].items():
        sub = [r for r in talks if r["split"] == "mustc_dev" and r["arm"] == arm]
        check(len(sub) == 3, f"br mustc_dev {arm} talks")
        close(sum(int(r["turns"]) for r in sub), exp["total_turns"], f"br mustc_dev {arm} turns")
        close(sum(int(r["empty_turns"]) for r in sub), exp["total_empty_turns"], f"br mustc_dev {arm} empty_turns")
        close(sum(int(r["overridden"]) for r in sub), exp["total_overridden"], f"br mustc_dev {arm} overridden")
        close(max(int(r["max_nonbody_streak"]) for r in sub), exp["max_nonbody_streak"], f"br mustc_dev {arm} streak")
        close(max(float(r["max_gap_ms"]) for r in sub), exp["max_gap_ms"], f"br mustc_dev {arm} max_gap_ms")
        close(sum(int(r["body_chars"]) for r in sub), exp["total_body_chars"], f"br mustc_dev {arm} body_chars")

    clip_map = {
        "co500_base": "co500_base",
        "co500_br24": "co500_br24",
        "oo500_br24": "oo500_br24",
        "oo500_base": "oo500_base_from_k6_c2",
    }
    for csv_arm, json_arm in clip_map.items():
        sub = [r for r in clips if r["arm"] == csv_arm]
        check(len(sub) == 40, f"br clip {csv_arm} count")
        exp = br["clips_40"][json_arm]
        rc = sum(int(r["ref_chars"]) for r in sub)
        close(sum(int(r["is_empty"]) for r in sub), exp["empty_clips"], f"br clip {csv_arm} empty_clips")
        close(sum(int(r["empty_turns"]) for r in sub), exp["empty_turns"], f"br clip {csv_arm} empty_turns")
        close(sum(int(r["overridden"]) for r in sub), exp["overridden"], f"br clip {csv_arm} overridden")
        close(sum(float(r["xl_empty_zero"]) for r in sub) / 40, exp["xl_empty_zero"], f"br clip {csv_arm} xl0")
        close(sum(float(r["xxl_empty_zero"]) for r in sub) / 40, exp["xxl_empty_zero"], f"br clip {csv_arm} xxl0")
        close(
            sum(int(r["ref_chars"]) * float(r["xxl_nonbody_zero"]) for r in sub) / rc,
            exp["xxl_nonbody_zero_ref_weighted"],
            f"br clip {csv_arm} xxl_nb0_rw",
        )

    # Verify acl60_dev_paired independent CIs
    br_acl: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in talks:
        if r["split"] == "acl60_dev":
            br_acl[r["arm"]].append(r)
    for r in read_csv("dev_2x2_per_talk.csv"):
        if r["arm"] == "dev_co500":
            br_acl["dev_co500"].append(r)
    for r in read_csv("fulltalk_per_talk.csv"):
        if r["split"] == "acl60_dev" and r["arm"] == "a18_open_500_c2":
            br_acl["a18_open_500_c2"].append(r)
    for pair_key, rec in br["acl60_dev_paired"].items():
        new_arm, base_arm = pair_key.split(" - ")
        _check_ci_record(rec, f"br_acl60_dev/{pair_key}", br_acl[new_arm], br_acl[base_arm])

    # Verify arms_manifest provenance notes
    am = read_json("arms_manifest.json")["runs"]
    check(am["en_zh_k6_zero_20261230_r1"].get("completion_mode") == "staged_receipts_no_top_level_complete_json", "k6_zero completion_mode")
    check(len(am["en_zh_k6_zero_20261230_r1"].get("stage_receipts", [])) == 3, "k6_zero stage_receipts")
    check("archive_note" in am["en_zh_fulltalk_addendum_20261230_r1_dev"], "addendum_dev archive_note")
    return len(talks), len(clips)


def verify_sha256_and_sanitization() -> int:
    manifest = read_json("published_sha256.json")
    checked = 0
    leak_pat = re.compile(r"ghp_[A-Za-z0-9]+|gho_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+|/hpc_stor01/")
    for rel, info in sorted(manifest.items()):
        p = ROOT / rel
        check(p.is_file(), f"missing published file: {rel}")
        actual = sha256_file(p)
        check(actual == info["sha256"], f"sha256 mismatch for {rel}")
        check(p.stat().st_size == info["bytes"], f"byte size mismatch for {rel}")
        if rel != "check_vc_results.py":
            txt = p.read_text(encoding="utf-8")
            check(not leak_pat.search(txt), f"unsanitized internal string in {rel}")
        checked += 1
    return checked


RECOMPUTE_BOOTSTRAP = False


def main() -> None:
    import argparse
    global RECOMPUTE_BOOTSTRAP
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arithmetic", action="store_true")
    mode.add_argument("--bootstrap", action="store_true")
    RECOMPUTE_BOOTSTRAP = parser.parse_args().bootstrap
    if RECOMPUTE_BOOTSTRAP:
        import numpy
        verify_fulltalk()
        verify_dev_2x2()
        verify_body_recovery()
        print(f"PASS NumPy {numpy.__version__}: independent 10,000-draw paired cluster intervals")
        return
    n_ft = verify_fulltalk()
    n_d2 = verify_dev_2x2()
    n_kt, n_kc, n_cal = verify_k6_and_calibration()
    n_eos = verify_eos_r2()
    n_bt, n_bc = verify_body_recovery()
    n_sha = verify_sha256_and_sanitization()
    print(
        f"PASS Python standard library: arithmetic, identities and artifact hashes "
        f"({n_ft} fulltalk talks, {n_d2} dev-2x2 talks, {n_kt}+{n_kc} K6 rows, "
        f"{n_cal} calibration rows, {n_eos} EOS-R2 streams, {n_bt}+{n_bc} BodyRecovery rows, "
        f"{n_sha} SHA-256 receipts)"
    )


if __name__ == "__main__":
    main()

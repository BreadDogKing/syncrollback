"""Reserve and audit the single paired Confirm50 evaluation after Stage A selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import soundfile

from stage01.sft_v2_eval import BASE, CHUNK_SAMPLES, RATE, _exact, _number, _paired, _read_arm, _scoring, select


CONFIRM_SHA = "741037d1a50cd7a497412d461ccc63a62f01d8bd6f138828a822341c607d8c3e"
ROOT = Path(__file__).resolve().parents[1] / "runs/en_zh_960ms_sft_v2_20261211_r1"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def _verified_selection(path: Path, run_root: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    selection = json.loads(raw)
    if selection["status"] != "one_checkpoint_locked" or selection["confirm50_opened"] is not False:
        raise ValueError("No Stage A selection lock")
    current = select(
        Path(selection["evaluation"]["path"]), Path(selection["reviews"]["human_review"]["inputs"]["path"]),
        Path(selection["reviews"]["xcomet"]["inputs"]["path"]),
    )
    if json.loads(json.dumps(current)) != selection:
        raise ValueError("Stage A selection inputs have drifted")
    checkpoint = selection["selected"]["checkpoint"]
    arm = selection["selected"]["arm"]
    if Path(checkpoint["path"]) != run_root / "npu_run" / "train" / arm:
        raise ValueError("Stage A selection is from a different run")
    return selection, raw


def reserve(selection_file: Path, run_root: Path) -> Path:
    output = run_root / "stage_b_once"
    if output.exists():
        raise FileExistsError("The once-only confirmation attempt was already reserved")
    selection, raw = _verified_selection(selection_file, run_root)
    lock = json.loads((run_root / "confirm50_lock.json").read_bytes())
    _exact(lock, {"manifest_sha256": CONFIRM_SHA, "n": 50, "distinct_talks": 50}, "frozen confirmation lock")
    output.mkdir(exist_ok=False, mode=0o700)
    _write(output / "reservation.json", {
        "selection_lock": str(selection_file.resolve()), "selection_lock_sha256": _digest(raw),
        "selection": selection, "manifest_sha256": CONFIRM_SHA,
    })
    return output


def _load_reserved(run_root: Path) -> tuple[list[dict], dict]:
    output = run_root / "stage_b_once"
    reservation = json.loads((output / "reservation.json").read_bytes())
    if reservation["manifest_sha256"] != CONFIRM_SHA:
        raise ValueError("Confirmation reservation hash mismatch")
    raw = (run_root / "PRIVATE_confirm50.jsonl").read_bytes()
    if _digest(raw) != CONFIRM_SHA:
        raise ValueError("Frozen confirmation manifest digest mismatch")
    records = [json.loads(line) for line in raw.splitlines()]
    if len(records) != 50 or len({row["id"] for row in records}) != 50 or len({
        Path(row["wav_path"]).stem for row in records
    }) != 50:
        raise ValueError("The confirmation manifest must have 50 independent talks")
    for record in records:
        start = round(_number(record["offset_sec"], record["id"]) * RATE)
        size = round(_number(record["duration_sec"], record["id"]) * RATE)
        info = soundfile.info(record["wav_path"])
        if info.samplerate != RATE or info.channels != 1 or not (0 <= start < start + size <= info.frames):
            raise ValueError(f"Invalid Confirm50 waveform extent: {record['id']}")
        record.update(start_sample=start, end_sample=start + size,
                      turn_end_samples=[*range(CHUNK_SAMPLES, size, CHUNK_SAMPLES), size])
    return records, reservation


def audit(run_root: Path) -> None:
    records, reservation = _load_reserved(run_root)
    output = run_root / "stage_b_once"
    selected = reservation["selection"]["selected"]
    arm = selected["arm"]
    base = _read_arm(output / BASE, records, BASE)
    candidate = _read_arm(output / arm, records, arm)
    _exact(base["config"], reservation["selection"]["base_v2_config"], "base_v2")
    _exact(candidate["config"], {**base["config"], "joint_sft_checkpoint": selected["checkpoint"]["path"]}, arm)
    _write(output / "paired_result.json", {
        "reservation": reservation, "scoring": _scoring(), "base_v2": base,
        "candidate": candidate, "automatic": _paired(base["metrics"], candidate["metrics"]),
        "human_review": "pending", "xcomet": "pending", "release": False,
    })


def score_inputs(run_root: Path) -> None:
    output = run_root / "stage_b_once"
    report = json.loads((output / "paired_result.json").read_bytes())
    score_dir = output / "xcomet"
    score_dir.mkdir()
    with (score_dir / "input.jsonl").open("x", encoding="utf-8") as handle:
        for arm in ("base_v2", "candidate"):
            for row in report[arm]["per_utterance"]:
                handle.write(json.dumps({"id": f"{arm}/{row['id']}", "src": row["source"],
                                         "mt": row["prediction"], "ref": row["reference"]}, ensure_ascii=False) + "\n")


def score_audit(run_root: Path) -> None:
    from statistics import mean

    output = run_root / "stage_b_once"
    report = json.loads((output / "paired_result.json").read_bytes())
    score_dir = output / "xcomet"
    rows = [json.loads(line) for line in (score_dir / "input.jsonl").read_bytes().splitlines()]
    summary = json.loads((score_dir / "summary.json").read_bytes())
    scores = json.loads((score_dir / "scores.json").read_bytes())
    protocol = report["reservation"]["selection"]["scoring"]["xcomet"]
    weights = Path(protocol["weights"]["path"])
    from stage01.sft_v2_eval import _sha256

    if (_sha256(weights) != protocol["weights"]["sha256"] or Path(summary["checkpoint"]).resolve() != weights
            or summary["input_sha256"] != _sha256(score_dir / "input.jsonl") or summary["device"] != "npu"):
        raise ValueError("Confirmation XCOMET inputs or runtime drifted")
    expected = [{"id": f"{arm}/{row['id']}", "src": row["source"], "mt": row["prediction"], "ref": row["reference"]}
                for arm in ("base_v2", "candidate") for row in report[arm]["per_utterance"]]
    ids = [row["id"] for row in expected]
    if rows != expected or summary["ids"] != ids or set(scores) != set(ids) or len(ids) != 100:
        raise ValueError("Incomplete confirmation XCOMET pairing")
    scores_by_arm = {arm: mean(_number(scores[uid]["score"], uid) for uid in ids if uid.startswith(f"{arm}/"))
                     for arm in ("base_v2", "candidate")}
    delta = scores_by_arm["candidate"] - scores_by_arm["base_v2"]
    _write(output / "xcomet_result.json", {"protocol": protocol, "means": scores_by_arm, "delta": delta,
                                           "paired_result_sha256": _digest((output / 'paired_result.json').read_bytes()),
                                           "pass": delta >= report["reservation"]["selection"]["thresholds"]["xcomet_min_delta"],
                                           "release": False, "human_review": "pending"})


def human_gate(report: dict, review: list[dict]) -> dict:
    arms = ("base_v2", "candidate")
    expected = {(arm, row["id"]): row for arm in arms for row in report[arm]["per_utterance"]}
    validated = {}
    for row in review:
        key = (row["arm"], row["id"])
        if key not in expected or key in validated:
            raise ValueError(f"Unexpected or duplicate human review: {key}")
        evidence = expected[key]
        _exact(row, {"evidence_sha256": evidence["evidence_sha256"],
                     "history_protocol": "actual_committed_prefix", "source_verified": True}, str(key))
        if not all(isinstance(row[field], str) and row[field].strip() for field in ("reviewer", "rationale")):
            raise ValueError(f"Reviewer and rationale required for {key}")
        for field in ("true_repeat", "material_omission", "final_turn_omission", "critical_error"):
            if type(row[field]) is not bool:
                raise ValueError(f"{key}: invalid {field}")
        expected_waits = {turn["turn_idx"] for turn in evidence["turns"] if turn["immediate_eos_wait"]}
        for verdict in row["immediate_eos_reviews"]:
            if (type(verdict["turn_idx"]) is not int or verdict["turn_idx"] not in expected_waits
                    or verdict["decision"] not in ("should_wait", "should_write", "uncertain")):
                raise ValueError(f"{key}: invalid same-history immediate EOS verdict")
            expected_waits.remove(verdict["turn_idx"])
        if expected_waits:
            raise ValueError(f"{key}: incomplete same-history immediate EOS review")
        turn = row["key_recovery_turn"]
        if turn is not None and (key[0] == "base_v2" or type(turn) is not int
                                 or not 0 <= turn < len(evidence["turns"])
                                 or not evidence["turns"][turn]["new_nonspace_chars"]):
            raise ValueError(f"{key}: invalid key recovery turn")
        validated[key] = row
    if expected.keys() != validated.keys():
        raise ValueError("Incomplete paired human review")

    thresholds = report["reservation"]["selection"]["thresholds"]
    fields = ("true_repeat", "material_omission", "final_turn_omission", "critical_error")
    counts = {arm: {field: sum(row[field] for key, row in validated.items() if key[0] == arm) for field in fields}
              for arm in arms}
    waits = {arm: {decision: sum(verdict["decision"] == decision for key, row in validated.items()
                                 if key[0] == arm for verdict in row["immediate_eos_reviews"])
                   for decision in ("should_wait", "should_write", "uncertain")} for arm in arms}
    recovered, final_only, new_critical = [], [], []
    for (arm, uid), row in validated.items():
        if arm != "candidate":
            continue
        base = validated["base_v2", uid]
        source_key = row.get("critical_error_source_key")
        if row["critical_error"] and (not base["critical_error"] or not source_key
                                      or source_key != base.get("critical_error_source_key")):
            new_critical.append(uid)
        index = row["key_recovery_turn"]
        if index is not None:
            if not base["material_omission"]:
                raise ValueError(f"{uid}: key recovery has no matching base omission")
            recovered.append(uid)
            if expected[arm, uid]["turns"][index]["is_final_turn"]:
                final_only.append(uid)
    checks = {
        "true_repeats_within_limit": counts["candidate"]["true_repeat"] <= thresholds["true_repeat_max_per_split"],
        "omissions_not_increased": counts["candidate"]["material_omission"] - counts["base_v2"]["material_omission"]
        <= thresholds["material_omission_increase_max"],
        "same_history_review_resolved": not any(counts["uncertain"] for counts in waits.values()),
        "no_new_critical_error": len(new_critical) <= thresholds["new_critical_errors_max"],
        "key_recovery_minimum": len(recovered) >= thresholds["key_recoveries_min_total"],
        "no_final_only_recovery": len(final_only) <= thresholds["final_only_recoveries_max"],
    }
    return {"checks": checks, "pass": all(checks.values()), "counts": counts, "immediate_eos_verdicts": waits,
            "key_recoveries": recovered, "final_only_recoveries": final_only, "new_critical_errors": new_critical}


def release_audit(run_root: Path, review_path: Path) -> None:
    output = run_root / "stage_b_once"
    report_raw = (output / "paired_result.json").read_bytes()
    report = json.loads(report_raw)
    scores_raw = (output / "xcomet_result.json").read_bytes()
    scores = json.loads(scores_raw)
    review_raw = review_path.read_bytes()
    review = json.loads(review_raw)
    report_sha = _digest(report_raw)
    if scores["paired_result_sha256"] != report_sha or review["paired_result_sha256"] != report_sha:
        raise ValueError("Confirmation review or XCOMET does not match the paired decode")
    manual = human_gate(report, review["rows"])
    _write(output / "release_decision.json", {
        "eligible": report["automatic"]["automatic_pass"] is True and scores["pass"] is True and manual["pass"],
        "automatic": report["automatic"], "xcomet": scores, "human_review": manual,
        "paired_result_sha256": report_sha, "human_review_sha256": _digest(review_raw),
        "xcomet_result_sha256": _digest(scores_raw), "attribution": "combined_v2_only",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reserve", "validate", "audit", "score-inputs", "score-audit", "release-audit"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.mode == "reserve":
        if args.selection is None:
            parser.error("--selection is required to reserve confirmation")
        print(reserve(args.selection, ROOT))
    elif args.mode == "validate":
        _load_reserved(ROOT)
    elif args.mode == "audit":
        audit(ROOT)
    elif args.mode == "score-inputs":
        score_inputs(ROOT)
    elif args.mode == "score-audit":
        score_audit(ROOT)
    else:
        if args.review is None:
            parser.error("--review is required for release-audit")
        release_audit(ROOT, args.review)


if __name__ == "__main__":
    main()

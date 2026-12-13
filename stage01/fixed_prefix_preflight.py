"""Validate a frozen 960 ms cohort and aligned fixed-reference review returns."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from stage01.blind_listening import RATE, STEP, _read_pcm, digest, write_json


PRIMARY_LABELS = {"should_write", "should_wait", "final_content"}
ALL_LABELS = PRIMARY_LABELS | {"final_empty", "uncertain"}
WRITE_LABELS = {"should_write", "final_content"}


def _cohort(selection: Path, expected_sha256: str | None = None) -> tuple[str, dict]:
    payload = selection.read_bytes()
    selection_sha256 = digest(payload)
    if expected_sha256 is not None and selection_sha256 != expected_sha256:
        raise ValueError("Frozen selection SHA-256 mismatch")
    source = json.loads(payload)
    if source["scope"] != "listening_input_only_no_labels" or source["step_samples"] != STEP:
        raise ValueError("Invalid fixed-prefix audio selection input")
    cases = {}
    talks, utterances, extents = set(), set(), set()
    for row in source["cases"]:
        case = row["case"]
        wav, offset_raw, length_raw = row["audio"].rsplit(":", 2)
        offset, length = int(offset_raw), int(length_raw)
        extent = (Path(wav).resolve(), offset, length)
        if case in cases or row["talk"] in talks or row["id"] in utterances or extent in extents:
            raise ValueError("Duplicate case, talk, utterance ID or audio extent")
        expected = [*range(STEP, length, STEP), length]
        if (not Path(wav).is_absolute() or Path(wav).stem != row["talk"]
                or offset < 0 or length <= STEP or length % STEP == 0
                or row["ends"] != expected or any(type(end) is not int for end in row["ends"])):
            raise ValueError(f"{case}: invalid 960 ms geometry or missing real short tail")
        _read_pcm({"wav": wav, "offset": offset, "ends": expected, "pcm_sha256": row["pcm16_sha256"]})
        cases[case] = {"talk": row["talk"], "id": row["id"], "wav_path": wav, "offset_samples": offset,
                       "num_samples": length, "ends": expected, "pcm16_sha256": row["pcm16_sha256"]}
        talks.add(row["talk"])
        utterances.add(row["id"])
        extents.add(extent)
    if not cases:
        raise ValueError("Empty fixed-prefix audio cohort")
    return selection_sha256, cases


def inspect_audio(selection: Path, expected_sha256: str | None = None) -> dict:
    selection_sha256, cases = _cohort(selection, expected_sha256)
    return {"scope": "audio_preflight_not_semantic_review", "selection_sha256": selection_sha256,
            "windows": len(cases), "talks": len(cases), "turns": sum(len(case["ends"]) for case in cases.values()),
            "tail_samples": [case["num_samples"] % STEP for case in cases.values()],
            "reviewed_turns": 0, "runtime_verified": False}


def _read_return(path: Path, selection_sha256: str, keys: set[tuple[str, int]]) -> tuple[str, str, dict]:
    raw = path.read_bytes()
    parsed = json.loads(raw)
    reviewer = parsed.get("reviewer_id", "")
    if (not isinstance(reviewer, str) or not reviewer.strip() or parsed.get("previewed_future") is not False
            or parsed.get("review_mode") != "human"):
        raise ValueError("Require declared independent human return without future preview")
    if parsed.get("selection_sha256") != selection_sha256:
        raise ValueError("Return does not match selection SHA-256")
    rows = parsed.get("rows", [])
    indexed = {}
    for row in rows:
        key = (row.get("case"), row.get("round"))
        if type(row.get("round")) is not int or key in indexed or key not in keys:
            raise ValueError("Unexpected or duplicate return coverage key")
        indexed[key] = row
    if set(indexed) != keys:
        raise ValueError("Incomplete return coverage")
    return reviewer.strip(), digest(raw), indexed


def _check_turn(row: dict, is_final: bool, key: tuple[str, int]) -> None:
    if any(not isinstance(row.get(field), str) for field in ("history_zh", "label", "append_zh", "evidence")):
        raise ValueError(f"{key}: missing history, label, append or evidence")
    label, text = row["label"], row["append_zh"]
    allowed = {"final_content", "final_empty", "uncertain"} if is_final else {"should_write", "should_wait", "uncertain"}
    if label not in allowed or not row["evidence"].strip():
        raise ValueError(f"{key}: invalid label for cut or empty reason")
    if (label in WRITE_LABELS and not text.strip()) or (label not in WRITE_LABELS and text != ""):
        raise ValueError(f"{key}: invalid append for its label")


def verify_reference_returns(
    selection: Path, author: Path, reviewer: Path, expected_sha256: str | None = None,
) -> dict:
    selection_sha256, cases = _cohort(selection, expected_sha256)
    keys = {(case, turn) for case, item in cases.items() for turn in range(1, len(item["ends"]) + 1)}
    author_id, author_pin, authored = _read_return(author, selection_sha256, keys)
    reviewer_id, reviewer_pin, reviewed = _read_return(reviewer, selection_sha256, keys)
    if author_id.casefold() == reviewer_id.casefold() or author_pin == reviewer_pin:
        raise ValueError("Require two distinct independent reviewers")
    totals: Counter[str] = Counter()
    talks_by_label: dict[str, set[str]] = defaultdict(set)
    rows, excluded = [], []
    for case, case_data in cases.items():
        history, trusted, target = "", True, ""
        turns = []
        for number, end in enumerate(case_data["ends"], 1):
            key = (case, number)
            first, second = authored[key], reviewed[key]
            is_final = number == len(case_data["ends"])
            _check_turn(first, is_final, key)
            _check_turn(second, is_final, key)
            if first["history_zh"] != history or second["history_zh"] != history:
                raise ValueError(f"{key}: mismatched committed reference history")
            if first["label"] != second["label"]:
                raise ValueError(f"{key}: reviewers disagree; lock a separate adjudication before replay")
            label = first["label"]
            trusted = trusted and label != "uncertain"
            text = first["append_zh"]
            if trusted:
                totals[label] += 1
                talks_by_label[label].add(case_data["talk"])
                target += text
            else:
                excluded.append({"case": case, "round": number,
                                 "reason": "uncertain" if label == "uncertain" else "uncertain_history"})
            turns.append({"turn_index": number - 1, "end_sample": end, "is_final_turn": is_final,
                          "label": label, "score": trusted, "target_text": text if trusted else ""})
            history += text
        entry = {key: val for key, val in case_data.items() if key != "ends"}
        rows.append({"case": case, **entry, "offset_sec": case_data["offset_samples"] / RATE,
                     "duration_sec": case_data["num_samples"] / RATE, "turns": turns, "target_text": target})
    insufficient = {label: {"turns": totals[label], "talks": len(talks_by_label[label])}
                    for label in sorted(PRIMARY_LABELS) if totals[label] < 4 or len(talks_by_label[label]) < 3}
    if insufficient:
        raise ValueError(f"Primary coverage gate failed: {insufficient}")
    return {"scope": "declared_review_preflight_not_runtime_or_promotion", "selection_sha256": selection_sha256,
            "return_sha256": {"author": author_pin, "independent_reviewer": reviewer_pin},
            "counts": {label: {"turns": totals[label], "talks": len(talks_by_label[label])}
                       for label in sorted(ALL_LABELS)},
            "excluded": excluded, "rows": rows, "runtime_verified": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    for mode in ("audio", "reviewed"):
        command = subparsers.add_parser(mode)
        command.add_argument("selection", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--expect-sha256", required=True)
        if mode == "reviewed":
            command.add_argument("--author", type=Path, required=True)
            command.add_argument("--reviewer", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.mode == "audio":
            report = inspect_audio(args.selection, args.expect_sha256)
        else:
            report = verify_reference_returns(args.selection, args.author, args.reviewer, args.expect_sha256)
        write_json(args.output, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"FIXED_PREFIX_PREFLIGHT_FAILED: {exc}\n")


if __name__ == "__main__":
    main()

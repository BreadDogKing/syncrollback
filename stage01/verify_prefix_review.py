"""Check independent returns for the pinned 24-window prefix review only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


CASES = tuple(f"W{index:02d}" for index in range(1, 25))
TURN_FIELDS = ("case", "round", "decision", "target_fragment", "heard_evidence", "note")
WINDOW_FIELDS = ("case", "whole_text_status", "note")
FOLLOWUP_FIELDS = ("case", "round", "classification", "evidence_round", "evidence")
ATTESTATIONS = (
    "first_pass_completed_without_future_rows_or_other_reviews",
    "first_pass_turn_table_unchanged_during_second_pass",
    "not_used_model_predictions_or_external_translations",
)
SUBMISSION_FIELDS = {
    "reviewer_id", "input_manifest_sha256", "phase1_completed_at_with_timezone",
    "phase1_turn_table_sha256", "phase2_completed_at_with_timezone", "notes", *ATTESTATIONS,
}


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _bundle_turns(bundle: Path, expected_hash: str) -> dict[str, list[dict]]:
    manifest = (bundle / "INPUTS.sha256").read_bytes()
    if _digest(manifest) != expected_hash:
        raise ValueError("Unexpected input manifest hash")
    files = {f"packets/{case}.jsonl" for case in CASES} | {
        "README.md", "turns_blank.tsv", "windows_blank.tsv", "followup_blank.tsv", "submission_blank.txt",
    }
    payloads = {}
    for line in manifest.decode("utf-8").splitlines():
        pin, _, name = line.partition("  ")
        if name not in files or name in payloads:
            raise ValueError(f"Unexpected or repeated bundle filename: {name!r}")
        payload = (bundle / name).read_bytes()
        if _digest(payload) != pin:
            raise ValueError(f"Input packet hash mismatch: {name}")
        payloads[name] = payload
    if payloads.keys() != files:
        raise ValueError("Incomplete bundle manifest")
    packets = {case: [json.loads(line) for line in payloads[f"packets/{case}.jsonl"].splitlines()]
               for case in CASES}
    for case, packet in packets.items():
        if not packet or any(turn.get("case") != case or turn.get("round") != index
                             for index, turn in enumerate(packet, 1)):
            raise ValueError(f"Invalid packet coverage for {case}")
    return packets


def _parse_tsv(payload: bytes, fields: tuple[str, ...], filename: str) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""), delimiter="\t", strict=True)
    if reader.fieldnames != list(fields):
        raise ValueError(f"Unexpected header in {filename}")
    rows = list(reader)
    if any(None in row or None in row.values() or any("\n" in value or "\r" in value or "\t" in value
                                                    for value in row.values()) for row in rows):
        raise ValueError(f"Malformed row in {filename}")
    return rows


def _read_submission(payload: bytes, turn_bytes: bytes, bundle_hash: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in payload.decode("utf-8").splitlines():
        key, separator, value = line.partition("=")
        if not separator or key in fields or key not in SUBMISSION_FIELDS:
            raise ValueError(f"Invalid attestation field: {key!r}")
        fields[key] = value.strip()
    if fields.keys() != SUBMISSION_FIELDS or any(fields.get(flag) != "yes" for flag in ATTESTATIONS):
        raise ValueError("Incomplete or negative independent-review attestation")
    if not fields["reviewer_id"]:
        raise ValueError("Missing reviewer ID")
    if fields["input_manifest_sha256"] != bundle_hash:
        raise ValueError("Submission input manifest hash mismatch")
    if fields["phase1_turn_table_sha256"] != _digest(turn_bytes):
        raise ValueError("Submission first-pass hash mismatch")
    first, second = (datetime.fromisoformat(fields[f"phase{index}_completed_at_with_timezone"])
                     for index in (1, 2))
    if first.utcoffset() is None or second.utcoffset() is None or second < first:
        raise ValueError("Invalid attestation timestamps: need ordered ISO 8601 times with offsets")
    return fields


def _turn_key(row: dict[str, str]) -> tuple[str, int]:
    return row["case"], int(row["round"])


def _later_evidence(row: dict[str, str], packet: list[dict], cut: int) -> bool:
    if row["classification"] in {"not_found_in_window", "uncertain"}:
        return not row["evidence_round"] and bool(row["evidence"].strip())
    if row["classification"] != "confirmed_late" or not row["evidence_round"].isdecimal():
        return False
    end = int(row["evidence_round"])
    quote = " ".join(row["evidence"].casefold().split())
    if not cut < end <= len(packet) or not quote:
        return False
    earlier = " ".join(" ".join(turn["new_en"] for turn in packet[cut:end - 1]).casefold().split())
    through_end = " ".join(" ".join(turn["new_en"] for turn in packet[cut:end]).casefold().split())
    return any(hit.end() > len(earlier)
               for hit in re.finditer(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", through_end))


def _read_review(root: Path, packets: dict[str, list[dict]], bundle_hash: str) -> dict:
    payloads = {name: (root / name).read_bytes()
                for name in ("submission.txt", "turns.tsv", "windows.tsv", "followup.tsv")}
    info = _read_submission(payloads["submission.txt"], payloads["turns.tsv"], bundle_hash)
    turns = _parse_tsv(payloads["turns.tsv"], TURN_FIELDS, "turns.tsv")
    windows = _parse_tsv(payloads["windows.tsv"], WINDOW_FIELDS, "windows.tsv")
    followups = _parse_tsv(payloads["followup.tsv"], FOLLOWUP_FIELDS, "followup.tsv")
    write_turns = {(case, item["round"]): item["new_zh"] for case, packet in packets.items()
                   for item in packet if item["new_zh"].strip()}
    if [_turn_key(row) for row in turns] != list(write_turns):
        raise ValueError(f"{root}: turn coverage/order mismatch")
    if [row["case"] for row in windows] != list(CASES):
        raise ValueError(f"{root}: window coverage/order mismatch")
    for row in turns:
        decision = row["decision"]
        if decision not in {"supported", "unsupported_at_cut", "semantic_issue", "uncertain"}:
            raise ValueError(f"{root}: missing or unknown turn decision")
        if decision != "supported" and (not all(row[key].strip() for key in TURN_FIELDS[3:])
                                        or row["target_fragment"] not in write_turns[_turn_key(row)]):
            raise ValueError(f"{root}: missing evidence or invalid target fragment for {_turn_key(row)}")
    for row in windows:
        status = row["whole_text_status"]
        if status not in {"adequate", "omission", "semantic_issue", "uncertain"} or (
                status != "adequate" and not row["note"].strip()):
            raise ValueError(f"{root}: missing window decision or reason for {row['case']}")
    delayed = {_turn_key(row) for row in turns if row["decision"] == "unsupported_at_cut"}
    followup_keys = [_turn_key(row) for row in followups]
    if len(followup_keys) != len(delayed) or set(followup_keys) != delayed:
        raise ValueError(f"{root}: follow-up coverage mismatch")
    for row in followups:
        case, cut = _turn_key(row)
        if not _later_evidence(row, packets[case], cut):
            raise ValueError(f"{root}: invalid later evidence for {(case, cut)}")
    return {"input_dir": str(root), "attestation": info,
            "sha256": {name: _digest(payload) for name, payload in payloads.items()},
            "turns": {_turn_key(row): row for row in turns},
            "windows": {row["case"]: row for row in windows},
            "followups": {_turn_key(row): row for row in followups}}


def verify_reviews(bundle: Path, first: Path, second: Path, expected_hash: str) -> dict:
    packets = _bundle_turns(bundle, expected_hash)
    reviews = (_read_review(first, packets, expected_hash), _read_review(second, packets, expected_hash))
    before, after = reviews
    if before["attestation"]["reviewer_id"].casefold() == after["attestation"]["reviewer_id"].casefold():
        raise ValueError("Expected two distinct reviewer IDs")
    differences = []
    for key, first_turn in before["turns"].items():
        second_turn = after["turns"][key]
        followups = [review["followups"].get(key) for review in reviews]
        evidence_status = [(row["classification"], row["evidence_round"]) if row else None for row in followups]
        if first_turn["decision"] != second_turn["decision"] or evidence_status[0] != evidence_status[1]:
            differences.append({
                "case": key[0], "round": key[1],
                "reviewer1": {**first_turn, "followup": followups[0]},
                "reviewer2": {**second_turn, "followup": followups[1]},
            })
    window_differences = [
        {"case": case, "reviewer1": before["windows"][case], "reviewer2": after["windows"][case]}
        for case in CASES if before["windows"][case]["whole_text_status"] != after["windows"][case]["whole_text_status"]
    ]
    return {
        "scope": "24_window_audit_not_training_clearance",
        "status": "awaiting_adjudication" if differences or window_differences else "matching_returns",
        "training_authorized": False,
        "input_manifest_sha256": expected_hash,
        "coverage": {"windows": len(packets), "rounds": sum(map(len, packets.values())),
                     "nonblank_turns": len(before["turns"])},
        "reviewers": [
            {"input_dir": review["input_dir"], "attestation": review["attestation"], "sha256": review["sha256"],
             "turn_counts": Counter(row["decision"] for row in review["turns"].values()),
             "window_counts": Counter(row["whole_text_status"] for row in review["windows"].values())}
            for review in reviews
        ],
        "turn_disagreements": differences, "window_disagreements": window_differences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--input-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify_reviews(args.bundle, args.first, args.second, args.input_manifest_sha256)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"PREFIX_REVIEW_INTAKE {report['status']}")


if __name__ == "__main__":
    main()

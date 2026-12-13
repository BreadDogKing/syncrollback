"""Independently check the SFT target build before allocating an NPU job."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from stage01.prepare_multiturn_sft import _file_sha256, build_turns


def audit_targets(targets: Path, original: Path, expected_rows: int = 4096) -> dict:
    provenance = json.loads((targets / "provenance.json").read_text())
    stats = json.loads((targets / "token_lengths.json").read_text())
    smoke_meta = json.loads((targets / "smoke_8.provenance.json").read_text())
    original_hash = _file_sha256(original)
    if (
        provenance["complete"] is not True or provenance["input"]["sha256"] != original_hash
        or provenance["input"]["records"] != expected_rows or stats["truncation_applied"] is not False
        or smoke_meta["original_manifest_sha256"] != original_hash
    ):
        raise ValueError("Target provenance does not match the original training manifest")
    inputs = {
        name: _file_sha256(targets / name)
        for name in ("train.jsonl", "alignment.jsonl", "token_lengths.json", "smoke_8.jsonl")
    }
    if any(inputs[name] != digest for name, digest in provenance["outputs_sha256"].items()):
        raise ValueError("Target artifact checksum mismatch")
    if inputs["smoke_8.jsonl"] != smoke_meta["dataset_sha256"]:
        raise ValueError("Smoke target checksum mismatch")
    maximum = empty_waits = total_turns = 0
    rows_by_id = {}
    with original.open("rb") as source, (targets / "train.jsonl").open() as train, (
        targets / "alignment.jsonl"
    ).open() as evidence:
        for row_number, (raw, train_line, audit_line) in enumerate(zip(source, train, evidence, strict=True), 1):
            record, row, audit = (json.loads(line) for line in (raw, train_line, audit_line))
            uid = record["id"]
            row_hash = hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest()
            if (
                uid in rows_by_id or any(row.get(key) != value for key, value in record.items())
                or audit["id"] != uid or audit["input_line"] != row_number
                or audit["input_line_sha256"] != row_hash
                or row["alignment_provenance"]["input_line_sha256"] != row_hash
                or audit["source_text"] != record["source_text"] or audit["target_text"] != record["target_text"]
                or audit["audio"]["wav_path"] != record["wav_path"]
            ):
                raise ValueError(f"Original record mismatch at {row_number}: {uid}")
            turns = row["turns"]
            expected, mapping = build_turns(
                record["target_text"], [item["char_span"] for item in audit["target_tokens"]],
                [item["end_sample"] for item in audit["source_tokens"]],
                audit["alignment_pairs_source_target"], round(record["duration_sec"] * 16_000),
            )
            if expected != turns or mapping != audit["target_tokens"]:
                raise ValueError(f"Release schedule does not match the alignment: {uid}")
            lengths = audit["turn_target_token_counts"]
            if len(lengths) != len(turns) or any(type(length) is not int or length < 0 for length in lengths):
                raise ValueError(f"Invalid target token audit: {uid}")
            total_turns += len(turns)
            empty_waits += sum(not turn["target_text"] for turn in turns[:-1])
            maximum = max(maximum, max(lengths))
            rows_by_id[uid] = row
    if len(rows_by_id) != expected_rows or maximum != stats["all"]["max"] or total_turns != stats["coverage"]["turns"]:
        raise ValueError("Target coverage differs from the build report")
    smoke = [json.loads(line) for line in (targets / "smoke_8.jsonl").read_text().splitlines()]
    if len(smoke) != 8 or len({row["id"] for row in smoke}) != 8 or any(
        row["turns"] != rows_by_id[row["id"]]["turns"] for row in smoke
    ):
        raise ValueError("Smoke targets are not an exact subset of final full-build targets")
    return {
        "verified": True, "rows": len(rows_by_id), "turns": total_turns, "nonfinal_empty_waits": empty_waits,
        "max_target_tokens": maximum, "max_new_tokens": max(48, maximum + 1), "sha256": inputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_targets(args.targets, args.original), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

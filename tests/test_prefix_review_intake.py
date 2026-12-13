import csv
import hashlib
import json
from pathlib import Path

import pytest


def _write_tsv(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def receipts(tmp_path):
    bundle = tmp_path / "bundle"
    (bundle / "packets").mkdir(parents=True)
    turns = []
    windows = []
    for index in range(1, 25):
        case = f"W{index:02d}"
        packet = [dict(case=case, round=1, new_en="Hello", new_zh="你好"),
                  dict(case=case, round=2, new_en="", new_zh="")]
        if case == "W07":
            packet.extend(dict(case=case, round=num, new_en=source, new_zh=target)
                          for num, source, target in ((3, "", ""), (4, "Reuters", ""),
                                                      (5, "alone", "一年"), (6, "", ""),
                                                      (7, "", ""), (8, "a year", "")))
        (bundle / "packets" / f"{case}.jsonl").write_text(
            "".join(json.dumps(turn) + "\n" for turn in packet), encoding="utf-8")
        turns.extend(dict(case=case, round=str(turn["round"]), decision="supported", target_fragment="",
                          heard_evidence="", note="") for turn in packet if turn["new_zh"])
        windows.append(dict(case=case, whole_text_status="adequate", note=""))
    for name in ("README.md", "turns_blank.tsv", "windows_blank.tsv", "followup_blank.tsv", "submission_blank.txt"):
        (bundle / name).write_text("synthetic fixture\n", encoding="utf-8")
    pins = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(bundle)}\n"
                   for path in sorted(bundle.rglob("*")) if path.is_file())
    (bundle / "INPUTS.sha256").write_text(pins, encoding="utf-8")
    pin = hashlib.sha256(pins.encode()).hexdigest()
    for reviewer in ("reviewer1", "reviewer2"):
        target = tmp_path / reviewer
        target.mkdir()
        rows = [dict(row) for row in turns]
        if reviewer == "reviewer1":
            row = next(row for row in rows if (row["case"], row["round"]) == ("W07", "5"))
            row.update(decision="unsupported_at_cut", target_fragment="一年",
                       heard_evidence="Reuters alone", note="No time unit yet")
        _write_tsv(target / "turns.tsv", tuple(rows[0]), rows)
        _write_tsv(target / "windows.tsv", tuple(windows[0]), windows)
        followup = "case\tround\tclassification\tevidence_round\tevidence\n"
        if reviewer == "reviewer1":
            followup += "W07\t5\tconfirmed_late\t8\ta year\n"
        (target / "followup.tsv").write_text(followup, encoding="utf-8")
        fields = {
            "reviewer_id": reviewer, "input_manifest_sha256": pin,
            "phase1_completed_at_with_timezone": "2026-12-10T22:00:00+08:00",
            "phase1_turn_table_sha256": hashlib.sha256((target / "turns.tsv").read_bytes()).hexdigest(),
            "phase2_completed_at_with_timezone": "2026-12-10T23:00:00+08:00",
            "first_pass_completed_without_future_rows_or_other_reviews": "yes",
            "first_pass_turn_table_unchanged_during_second_pass": "yes",
            "not_used_model_predictions_or_external_translations": "yes",
            "notes": "synthetic test data, not human review",
        }
        (target / "submission.txt").write_text("".join(f"{key}={value}\n" for key, value in fields.items()),
                                               encoding="utf-8")
    return bundle, tmp_path / "reviewer1", tmp_path / "reviewer2", pin


def test_preserves_disagreement_without_training_permission(receipts):
    from stage01.verify_prefix_review import verify_reviews

    report = verify_reviews(*receipts)
    assert report["status"] == "awaiting_adjudication"
    assert report["training_authorized"] is False
    assert report["coverage"] == {"windows": 24, "rounds": 54, "nonblank_turns": 25}
    assert [(row["case"], row["round"]) for row in report["turn_disagreements"]] == [("W07", 5)]
    assert report["turn_disagreements"][0]["reviewer1"]["followup"]["evidence"] == "a year"


@pytest.mark.parametrize(("name", "old", "new", "message"), [
    ("turns.tsv", "W01\t1\t", "W00\t1\t", "first-pass hash"),
    ("submission.txt", "reviewer_id=reviewer1", "reviewer_id=reviewer2", "distinct reviewer"),
    ("submission.txt", "not_used_model_predictions_or_external_translations=yes",
     "not_used_model_predictions_or_external_translations=no", "attestation"),
    ("followup.tsv", "\t8\ta year", "\t7\ta year", "later evidence"),
    ("followup.tsv", "W07\t5\tconfirmed_late\t8\ta year\n", "", "follow-up coverage"),
])
def test_invalid_reviews_fail_closed(receipts, name, old, new, message):
    from stage01.verify_prefix_review import verify_reviews

    path = receipts[1] / name
    contents = path.read_text(encoding="utf-8")
    assert old in contents
    path.write_text(contents.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        verify_reviews(*receipts)


def test_matching_hash_is_not_a_substitute_for_full_coverage(receipts):
    from stage01.verify_prefix_review import verify_reviews

    table = receipts[1] / "turns.tsv"
    old_hash = hashlib.sha256(table.read_bytes()).hexdigest()
    table.write_bytes(b"\n".join(table.read_bytes().splitlines()[:-1]) + b"\n")
    new_hash = hashlib.sha256(table.read_bytes()).hexdigest()
    attestation = receipts[1] / "submission.txt"
    attestation.write_text(attestation.read_text(encoding="utf-8").replace(old_hash, new_hash), encoding="utf-8")
    with pytest.raises(ValueError, match="turn coverage"):
        verify_reviews(*receipts)


def test_wrong_bundle_pin_fails_before_reading_receipts(receipts):
    from stage01.verify_prefix_review import verify_reviews

    with pytest.raises(ValueError, match="input manifest hash"):
        verify_reviews(*receipts[:3], "0" * 64)

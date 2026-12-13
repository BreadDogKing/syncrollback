import json

import pytest

from stage01 import sft_v2_confirm as confirm
from stage01.sft_v2_eval import THRESHOLDS


def test_reservation_does_not_touch_manifest_and_cannot_repeat(tmp_path, monkeypatch):
    selection_path = tmp_path / "selection.json"
    selection_path.write_text("{}")
    calls = []

    def verify(path, run_root):
        calls.append((path, run_root))
        return {"status": "one_checkpoint_locked"}, b"{}"

    monkeypatch.setattr(confirm, "_verified_selection", verify)
    (tmp_path / "confirm50_lock.json").write_text(json.dumps({
        "manifest_sha256": confirm.CONFIRM_SHA, "n": 50, "distinct_talks": 50,
    }))
    output = confirm.reserve(selection_path, tmp_path)
    assert output == tmp_path / "stage_b_once"
    assert (output / "reservation.json").is_file()
    with pytest.raises(FileExistsError, match="already reserved"):
        confirm.reserve(selection_path, tmp_path)
    assert calls == [(selection_path, tmp_path)]


def test_invalid_selection_does_not_consume_confirmation_attempt(tmp_path):
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps({"status": "pending"}))
    with pytest.raises(ValueError, match="No Stage A selection lock"):
        confirm.reserve(selection_path, tmp_path)
    assert not (tmp_path / "stage_b_once").exists()


def test_manifest_digest_failure_is_not_a_new_attempt(tmp_path):
    output = tmp_path / "stage_b_once"
    output.mkdir()
    (output / "reservation.json").write_text(json.dumps({"manifest_sha256": confirm.CONFIRM_SHA}))
    (tmp_path / "PRIVATE_confirm50.jsonl").write_text("synthetic, not the reserved manifest")
    with pytest.raises(ValueError, match="digest mismatch"):
        confirm._load_reserved(tmp_path)
    with pytest.raises(FileExistsError, match="already reserved"):
        confirm.reserve(tmp_path / "selection.json", tmp_path)


def test_release_requires_recovered_content_before_final_turn():
    arms = ("base_v2", "candidate")
    turns = [dict(turn_idx=0, is_final_turn=False, immediate_eos_wait=False, new_nonspace_chars=2),
             dict(turn_idx=1, is_final_turn=True, immediate_eos_wait=False, new_nonspace_chars=3)]
    report = {arm: {"per_utterance": [{"id": "synthetic", "evidence_sha256": arm, "turns": turns}]} for arm in arms}
    report["reservation"] = {"selection": {"thresholds": THRESHOLDS}}
    reviews = [dict(arm=arm, id="synthetic", evidence_sha256=arm, history_protocol="actual_committed_prefix",
                    source_verified=True, reviewer="reviewer", rationale="synthetic", true_repeat=False,
                    material_omission=(arm == "base_v2"), final_turn_omission=False, critical_error=False,
                    immediate_eos_reviews=[], key_recovery_turn=(0 if arm == "candidate" else None)) for arm in arms]
    assert confirm.human_gate(report, reviews)["pass"]
    reviews[1]["key_recovery_turn"] = 1
    assert not confirm.human_gate(report, reviews)["pass"]
    with pytest.raises(ValueError, match="Incomplete paired human review"):
        confirm.human_gate(report, reviews[:1])

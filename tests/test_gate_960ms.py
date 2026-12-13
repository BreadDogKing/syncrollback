import json
from pathlib import Path

import numpy as np
import pytest
import soundfile


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


@pytest.fixture
def gate(tmp_path):
    audio = tmp_path / "speech.wav"
    soundfile.write(audio, np.zeros(20000, dtype="float32"), 16000)
    reference = "这是一个有不同词语的中文句子。"
    records = [
        {"id": f"row-{index}", "wav_path": str(audio), "offset_sec": 0.125,
         "duration_sec": 1.1, "source_text": "This is a Chinese sentence with varied words.",
         "target_text": reference}
        for index in range(35)
    ]
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, records)
    adapter = tmp_path / "adapter"
    for name, model in [("base", None), ("candidate", str(adapter))]:
        arm = tmp_path / name
        arm.mkdir()
        (arm / "run_summary.json").write_text(json.dumps({
            "policy": "no_retain", "tgt_lang": "zh", "streaming_prompt_mode": "standard",
            "chunk_ms": 960, "max_new_tokens": 100, "whisper_padding_mask": False,
            "whisper_left_context_ms": 0, "whisper_do_normalize": True,
            "external_tail_truncation_enabled": False, "num_utterances": 15,
            "num_total_turns": 30, "num_non_final_turns": 15,
            "total_actual_resubmitted_old_frames": 0, "final_turn_received_old_frames": 0,
            "multiturn_adapter_dir": model,
        }), encoding="utf-8")
        predictions = []
        audits = []
        for record in records[:15]:
            uid = record["id"]
            predictions.append({"index": uid, "prediction": reference, "source_length": 1100.0})
            for turn_index, start, end, frames, text, char_start in [
                (0, 0, 960, 48, "这是一个", 0), (1, 960, 1100, 7, reference[4:], 4)
            ]:
                audits.append({
                    "utt_id": uid, "turn_idx": turn_index, "policy": "no_retain",
                    "is_final_turn": turn_index == 1, "chunk_start_ms": start, "chunk_end_ms": end,
                    "num_audio_frames_in_turn": frames, "committed_audio_frames": frames,
                    "actual_resubmitted_old_frames": 0, "planned_retain_frames": 0,
                    "external_rule_truncated": False, "stop_reason": "eos", "model_emitted_eos": True,
                    "raw_draft_tokens": 12, "accepted_tokens": 12, "accepted_text": text,
                    "char_start": char_start, "char_end": char_start + len(text),
                })
        write_jsonl(arm / "instances.omnisteval.jsonl", predictions)
        write_jsonl(arm / "turn_audit.jsonl", audits)
    return manifest, tmp_path / "base", tmp_path / "candidate", adapter


def test_sanity_short_final_grid_is_explicit_and_never_freezes_protocol(gate):
    from stage01.verify_gate_960ms import verify_split

    manifest, base, candidate, adapter = gate
    report = verify_split(manifest, "sanity15", base, candidate, adapter, 100)
    assert report["automatic_pass"] is True
    assert report["protocol_frozen"] is False
    assert report["status"] == "awaiting_omission_review"
    assert report["coverage"] == {"utterances": 15, "turns_per_arm": 30, "short_final_turns": 15}
    assert len(report["per_utterance"]) == 15


@pytest.mark.parametrize(("field", "wrong_value", "message"), [
    ("chunk_end_ms", 1920, "chunk_end_ms"),
    ("num_audio_frames_in_turn", 48, "num_audio_frames_in_turn"),
    ("actual_resubmitted_old_frames", 1, "actual_resubmitted_old_frames"),
    ("stop_reason", "max_tokens", "natural EOS"),
    ("accepted_text", "别的内容", "prediction reconstruction"),
])
def test_gate_rejects_short_tail_ledger_drift(gate, field, wrong_value, message):
    from stage01.verify_gate_960ms import verify_split

    manifest, base, candidate, adapter = gate
    audit = candidate / "turn_audit.jsonl"
    rows = list(map(json.loads, audit.read_text(encoding="utf-8").splitlines()))
    rows[1][field] = wrong_value
    write_jsonl(audit, rows)
    with pytest.raises(ValueError, match=message):
        verify_split(manifest, "sanity15", base, candidate, adapter, 100)


def test_gate_keeps_empty_predictions_and_reports_quality_failure(gate):
    from stage01.verify_gate_960ms import verify_split

    manifest, base, candidate, adapter = gate
    for name in ("turn_audit.jsonl", "instances.omnisteval.jsonl"):
        path = candidate / name
        rows = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
        if name == "turn_audit.jsonl":
            for turn in rows[:2]:
                turn.update(accepted_text="", char_start=0, char_end=0, accepted_tokens=0, raw_draft_tokens=0)
        else:
            rows[0]["prediction"] = ""
        write_jsonl(path, rows)
    report = verify_split(manifest, "sanity15", base, candidate, adapter, 100)
    assert report["automatic_pass"] is False
    assert report["candidate"]["empty_predictions"] == 1
    assert report["per_utterance"][0]["after"] == ""


def test_sanity_ledgers_cannot_substitute_for_holdout(gate):
    from stage01.verify_gate_960ms import verify_split

    manifest, base, candidate, adapter = gate
    with pytest.raises(ValueError, match="num_utterances"):
        verify_split(manifest, "holdout20", base, candidate, adapter, 100)

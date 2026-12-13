import pytest

from stage01.verify_smoke_960ms import verify_turn_grid


def _records():
    return [{"id": "test", "turns": [{"end_sample": 15360}, {"end_sample": 30720}]}]


def _audits():
    return [
        {
            "utt_id": "test", "turn_idx": index, "is_final_turn": index == 1,
            "chunk_start_ms": 960 * index, "chunk_end_ms": 960 * (index + 1),
            "num_audio_frames_in_turn": 48, "committed_audio_frames": 48,
            "actual_resubmitted_old_frames": 0, "planned_retain_frames": 0,
            "external_rule_truncated": False, "stop_reason": "eos", "model_emitted_eos": True,
            "immediate_eos_wait": index == 0,
        }
        for index in range(2)
    ]


def test_valid_960ms_smoke_grid():
    assert verify_turn_grid(_records(), _audits()) == {
        "turns": 2, "natural_eos": 2, "final_natural_eos": 1, "immediate_eos": 1,
    }


@pytest.mark.parametrize("change", [
    {"chunk_end_ms": 1000}, {"num_audio_frames_in_turn": 50},
    {"actual_resubmitted_old_frames": 1}, {"external_rule_truncated": True},
])
def test_960ms_smoke_rejects_protocol_drift(change):
    audits = _audits()
    audits[0].update(change)
    with pytest.raises(ValueError, match="protocol drift"):
        verify_turn_grid(_records(), audits)

from pathlib import Path

import pytest

from stage01.prepare_pilot_960ms import make_record


def make_inputs(tmp_path: Path) -> tuple[dict, dict]:
    audio = f"{tmp_path}/ted_1.wav:15360:15520"
    return (
        {"id": "ted_1_1", "audio": audio, "n_frames": "15520", "src_text": "Well, yes.",
         "src_lang": "en", "tgt_lang": "zh", "tgt_text": "是的。", "trajectory": "['', '是的。']"},
        {"id": "ted_1_1", "audio": audio, "turns": 2, "timestamp_status": "exact",
         "target_replay_exact": True, "source_replay_exact": True},
    )


def test_reconstruct_reference_without_changing_wait_or_short_tail(tmp_path):
    raw, inventory = make_inputs(tmp_path)
    row = make_record(raw, inventory)
    assert (row["offset_sec"], row["duration_sec"]) == (0.96, 0.97)
    assert [turn["target_text"] for turn in row["turns"]] == ["", "是的。"]
    assert [turn["end_sample"] for turn in row["turns"]] == [15360, 15520]
    assert [turn["is_final_turn"] for turn in row["turns"]] == [False, True]
    assert row["target_text"] == raw["tgt_text"]


@pytest.mark.parametrize("mutation", ["wrong_audio", "reconstruction", "not_exact", "wrong_grid"])
def test_reject_drift_from_pinned_window(tmp_path, mutation):
    raw, inventory = make_inputs(tmp_path)
    if mutation == "wrong_audio":
        raw["audio"] = raw["audio"].replace(":15360:", ":0:")
    elif mutation == "reconstruction":
        raw["tgt_text"] = "不。"
    elif mutation == "not_exact":
        inventory["source_replay_exact"] = False
    elif mutation == "wrong_grid":
        raw["trajectory"] = "['是的。']"
    with pytest.raises(ValueError):
        make_record(raw, inventory)

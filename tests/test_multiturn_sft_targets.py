import pytest

from stage01.prepare_multiturn_sft import build_turns, map_source_word_times, resolve_audio_interval


def test_source_word_end_controls_visibility_and_all_links_count():
    turns, audit = build_turns(
        "甲乙丙", [(0, 1), (1, 2), (2, 3)],
        [16000, 16001, 31000], [(0, 0), (0, 1), (1, 1), (2, 2)], 41000,
    )
    assert [turn["target_text"] for turn in turns] == ["甲", "乙丙", ""]
    assert audit[1]["direct_source_indices"] == [0, 1]
    assert audit[1]["ready_sample"] == 16001


def test_reordered_target_is_prefix_monotonic_and_preserves_wait():
    turns, audit = build_turns(
        "甲乙丙", [(0, 1), (1, 2), (2, 3)],
        [4000, 19000, 34000], [(2, 0), (0, 1), (1, 2)], 50000,
    )
    assert [turn["target_text"] for turn in turns] == ["", "", "甲乙丙", ""]
    assert [row["release_sample"] for row in audit] == [34000, 34000, 34000]


def test_unaligned_lexical_unit_flushes_rest_at_real_tail_including_spaces():
    text = "  欢迎  来到 A B。  "
    turns, audit = build_turns(
        text, [(2, 4), (6, 8), (9, 10), (11, 12), (12, 13)],
        [8000, 14000], [(0, 0), (1, 2), (1, 3)], 32768,
    )
    assert turns == [
        {"turn_index": 0, "end_sample": 16000, "target_text": "  欢迎", "is_final_turn": False},
        {"turn_index": 1, "end_sample": 32000, "target_text": "", "is_final_turn": False},
        {"turn_index": 2, "end_sample": 32768, "target_text": "  来到 A B。  ", "is_final_turn": True},
    ]
    assert "".join(turn["target_text"] for turn in turns) == text
    assert audit[1]["ready_sample"] == 32768


def test_exact_multiple_and_audio_shorter_than_one_second():
    for total, ends in [(16000, [16000]), (32000, [16000, 32000]), (511, [511])]:
        turns, _ = build_turns("甲", [(0, 1)], [total], [(0, 0)], total)
        assert [turn["end_sample"] for turn in turns] == ends
        assert turns[-1]["target_text"] == "甲"
        assert sum(turn["is_final_turn"] for turn in turns) == 1


def test_source_time_map_preserves_original_tokens_and_defers_unverified_words():
    words = [
        {"word": "we", "start": 0.01, "end": 0.12},
        {"word": "saw", "start": 0.12, "end": 0.21},
        {"word": "u", "start": 0.21, "end": 0.27},
        {"word": "s", "start": 0.27, "end": 1.21},
        {"word": "<unk>", "start": 1.21, "end": 1.5},
    ]
    source = map_source_word_times("We saw U.S. changes.", words, 36000)
    assert [item["text"] for item in source] == ["We", "saw", "U.S.", "changes."]
    assert [item["timed_word_indices"] for item in source] == [[0], [1], [2, 3], []]
    assert [item["end_sample"] for item in source] == [1920, 3360, 19360, 36000]


def test_fractional_sample_word_end_rounds_up_not_early():
    result = map_source_word_times("a", [{"word": "a", "start": 0, "end": 1.00001}], 32000)
    assert result[0]["end_sample"] == 16001


def test_audio_interval_caps_at_actual_tail_and_rejects_out_of_range():
    row = {"offset_sec": 1.0, "duration_sec": 1.1}
    interval = resolve_audio_interval(row, 16000, 32768)
    assert interval["native_start_sample"] == 16000
    assert interval["native_end_sample"] == 32768
    assert interval["segment_samples_16khz"] == 16768
    with pytest.raises(ValueError, match="audio interval"):
        resolve_audio_interval(row, 16000, 16000)


@pytest.mark.parametrize("pairs", [[], [(2, 0)], [(-1, 0)], [(0, 2)], [(0.1, 0)], [(True, 0)], [(0,)], [(0, 0), (0, 0)]])
def test_bad_alignment_is_rejected(pairs):
    with pytest.raises(ValueError, match="alignment"):
        build_turns("甲乙", [(0, 1), (1, 2)], [1000], pairs, 18000)


@pytest.mark.parametrize("spans", [[(0, 1)], [(0, 2), (1, 2)], [(0, 0), (0, 2)]])
def test_bad_target_spans_are_rejected(spans):
    with pytest.raises(ValueError, match="target spans"):
        build_turns("甲乙", spans, [1000], [(0, 0)], 18000)


@pytest.mark.parametrize("start,end", [(0.3, 0.2), (-0.1, 0.2), (0, float("nan")), (0, 2.0)])
def test_bad_word_time_is_rejected(start, end):
    with pytest.raises(ValueError, match="word time"):
        map_source_word_times("a", [{"word": "a", "start": start, "end": end}], 16000)

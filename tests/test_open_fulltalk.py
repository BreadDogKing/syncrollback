"""Whole-user window and the position strategy used for the long recordings."""
import numpy as np
import pytest
import torch

from stage01.open_fulltalk import FullTalkStream, compact, run_fulltalk
from test_stage01_pipeline_e2e import _build_tiny_backbone


def commit(model, state, keep, text):
    model.commit_turn(
        state, torch.randn(1, 8, 64), text, keep_audio_frames=keep,
        audio_source_start_sample=state.total_committed_audio_frames * 320,
        open_empty=True, max_open_empty_turns=8, physical_final=False,
    )


@torch.inference_mode()
@pytest.mark.parametrize("first_keep", [0, 8])
@pytest.mark.parametrize("allow_whole", [True, False])
def test_window_never_keeps_headerless_continuation(first_keep, allow_whole):
    model = _build_tiny_backbone()
    state = model.init_streaming_state("zh")
    system = state.system_cache_len
    commit(model, state, 8, [7])
    commit(model, state, first_keep, [])
    for _ in range(7):
        commit(model, state, 8, [])
    assert state.open_streak == 8
    assert compact(state, system + 30, system + 20) == 0
    commit(model, state, 8, [])  # ninth empty closes the first multi-block group
    assert not state.turn_is_open
    commit(model, state, 8, [])
    commit(model, state, 8, [6])
    spans = list(state.turn_spans)
    original = list(state.past_key_values)
    total = state.past_key_values.get_seq_length()
    # Force the naive suffix boundary to land on the second physical block.
    low = total - spans[1 if allow_whole else 2].turn_start + system
    assert spans[2].audio_span[0] == spans[2].turn_start
    assert compact(state, total, low) == 0
    expected_index = 1 if allow_whole else 10
    start = spans[expected_index].turn_start
    removed = compact(state, total - 1, low)
    assert removed == start - system
    assert state.turn_spans[0].turn_start == system
    assert state.turn_spans[0].audio_span[0] > system
    assert state.past_key_values.get_seq_length() == total - removed <= low
    for old, new in zip(spans[expected_index:], state.turn_spans, strict=True):
        assert old.source_turn_index == new.source_turn_index
        assert old.source_frame_span == new.source_frame_span
        assert old.turn_start == new.turn_start + removed
    for old, new in zip(original, state.past_key_values, strict=True):
        for raw, kept in zip(old, new, strict=True):
            assert torch.equal(kept, torch.cat([raw[:, :, :system], raw[:, :, start:]], dim=2))

    # Inspect actual Qwen rotary calls for a single cached forward after compaction.
    calls = []
    handle = model.llm.model.rotary_emb.register_forward_pre_hook(
        lambda module, args: calls.append(args[1].clone())
    )
    try:
        model._append_embeds_to_state(state, torch.randn(1, 2, 64))
    finally:
        handle.remove()
    pos = total - removed
    assert torch.equal(calls[0], torch.arange(pos, pos + 2)[None])
    assert torch.equal(calls[1], torch.arange(pos + 2)[None])


@torch.inference_mode()
def test_fulltalk_window_entry_and_final():
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    with pytest.raises(ValueError, match="legacy"):
        FullTalkStream(model).commit_turn(max_kv_len=8192)

    def eos(_, args, output):
        output.logits[..., model._im_end_id] = 1e5

    handle = model.llm.register_forward_hook(eos)
    try:
        instance, turns, events = run_fulltalk(
            model, np.zeros(10 * 15360 + 501, dtype=np.float32), utt_id="fixture", open_empty=True
        )
    finally:
        handle.remove()
    assert len(turns) == len(events) == 11
    assert [t["open_streak"] for t in turns] == list(range(1, 9)) + [0, 1, 0]
    assert turns[-1]["end_of_speech_prompt"] and events[-1][1] == 0
    assert not instance["prediction"]

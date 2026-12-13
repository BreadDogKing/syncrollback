from types import SimpleNamespace

import pytest
import torch

from batched_commit import commit


def stub(prefix=(7, 8), suffix=(9,)):
    ledger = []

    def encode(tokens):
        return torch.tensor([[[token] for token in tokens]])

    def append(state, embeds):
        ledger.append(tuple(embeds.flatten().tolist()))
        state.length += embeds.shape[1]

    model = SimpleNamespace(
        _append_embeds_to_state=append,
        _streaming_user_audio_prompt_embeds=lambda language, is_final_turn: (encode(prefix), encode(suffix if not is_final_turn else (10, 11))),
        _encode_ids_embeds=encode,
        _encode_text_embeds=lambda text: encode((0, 1)) if text == "<|im_end|>\n" else None,
    )
    state = SimpleNamespace(length=6, tgt_lang="zh", total_committed_audio_frames=0, total_committed_text_tokens=0,
                            committed_token_ids=[], turn_spans=[], turn_index=0)
    state.past_key_values = SimpleNamespace(get_seq_length=lambda: state.length)
    return model, state, ledger, encode


def test_commit_keeps_the_same_prompt_audio_text_order_and_positions():
    model, state, ledger, encode = stub()
    commit(model, state, encode((12, 13)), [14], keep_audio_frames=2, is_final_turn=True)
    assert ledger == [(7, 8, 12, 13, 10, 11, 14, 0, 1)]
    assert state.length == 15 and state.turn_index == 1
    assert state.total_committed_audio_frames == 2 and state.total_committed_text_tokens == 1
    assert state.committed_token_ids == [14]
    span, = state.turn_spans
    assert (span.turn_start, span.audio_span, span.text_span) == (6, (8, 10), (12, 15))


def test_commit_keeps_empty_eos_closure_and_rejects_pruning_or_tail_retention():
    model, state, ledger, encode = stub()
    for settings in ({"keep_audio_frames": 1}, {"keep_audio_frames": 2, "max_kv_len": 100}):
        with pytest.raises(ValueError, match="unpruned no_retain"):
            commit(model, state, encode((12, 13)), [], **settings)
    assert ledger == [] and state.turn_index == 0
    commit(model, state, encode((12, 13)), [], keep_audio_frames=2)
    assert ledger == [(7, 8, 12, 13, 9, 0, 1)]
    assert state.total_committed_text_tokens == 0 and state.turn_index == 1

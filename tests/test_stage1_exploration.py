from types import SimpleNamespace

import pytest
import torch


def test_reference_cut_and_complete_coverage():
    from stage01.causal_boundaries import reference_cut, coverage

    words = [[320, 1600]]
    assert reference_cut(words, 320)['required'] == 0
    assert reference_cut(words, 1600)['category'] == 'boundary'
    assert not reference_cut(words, 640)['main']
    cut = reference_cut(words, 641)
    assert cut['required'] == 2 and cut['main']
    assert coverage(cut, 641, 321, 641) == 'partial'
    assert coverage(cut, 641, 1, 641) == 'full'
    assert reference_cut(None, 641)['category'] == 'missing'
    with pytest.raises(ValueError):
        coverage(cut, 641, 1, 640)


def test_batched_partial_full_hold_and_short_final():
    from proposed_modules.batched_stream_commit import commit

    ledger = []
    state = SimpleNamespace(tgt_lang='zh', turn_index=0, committed_token_ids=[], turn_spans=[],
                            total_committed_audio_frames=0, total_committed_text_tokens=0,
                            past_key_values=SimpleNamespace(get_seq_length=lambda: 6 + len(ledger)))

    def encode(ids):
        return torch.tensor(ids).reshape(1, -1, 1)

    model = SimpleNamespace(
        _append_embeds_to_state=lambda current, embeds: ledger.extend(embeds.flatten().tolist()),
        _streaming_user_audio_prompt_embeds=lambda language, is_final_turn: (encode([2]), encode([4 if is_final_turn else 3])),
        _encode_ids_embeds=encode, _encode_text_embeds=lambda text: encode([9]))
    commit(model, state, encode([10, 11, 12]), [5], keep_audio_frames=1)
    commit(model, state, encode([11, 12]), [], keep_audio_frames=0)
    commit(model, state, encode([11, 12]), [6], keep_audio_frames=0)
    commit(model, state, encode([11]), [], keep_audio_frames=1, is_final_turn=True)
    assert ledger == [2, 10, 3, 5, 9, 2, 3, 6, 9, 2, 11, 4, 9]
    assert [span.audio_span for span in state.turn_spans] == [(7, 8), (12, 12), (16, 17)]
    assert [span.text_span for span in state.turn_spans] == [(9, 11), (13, 15), (18, 19)]
    assert state.turn_index == 4 and state.total_committed_audio_frames == 2
    assert state.total_committed_text_tokens == 2 and state.committed_token_ids == [5, 6]
    with pytest.raises(ValueError):
        commit(model, state, encode([1]), [], keep_audio_frames=1, max_kv_len=10)


def test_exact_quota_and_receipt_including_short_final():
    from stage01.causal_boundaries import fixed_quota, CHUNK, FRAME, reference_cut
    from stage01.evaluate_stage1 import physical_word_observations

    assert [fixed_quota(i, 5, 3) for i in range(3)] == [1, 2, 2]
    words = [[CHUNK-91, CHUNK+1]]
    rec = dict(id="x", samples=CHUNK+1, word_intervals=words,
               cuts=[dict(cut=CHUNK, **reference_cut(words, CHUNK))])
    turns = []
    for i in (0, 1):
        start = i*(CHUNK-FRAME)
        turns.append(dict(utt_id="x", turn_idx=i, is_final_turn=bool(i), end_sample=CHUNK+i,
                          new_start_sample=i*CHUNK, received_start_sample=start,
                          carried_samples=i*FRAME, actual_resubmitted_old_frames=i,
                          planned_retain_frames=1-i, raw_slice_start_sample=start,
                          llm_old_end_sample=i*CHUNK, adapted_valid_frames=1 if i else 48,
                          num_audio_frames_in_turn=1 if i else 48))
    result = physical_word_observations(rec, turns)
    assert result['total'] == 1 and result['cuts'][0]['llm_received_full_coverage']
    turns[1]['raw_slice_start_sample'] += FRAME
    with pytest.raises(ValueError):
        physical_word_observations(rec, turns)


def test_predecode_receipt_rejects_wrong_draft_and_double_subtraction():
    from stage01.causal_boundaries import CHUNK, FRAME, reference_cut
    from stage01.evaluate_stage1 import physical_word_observations

    words = [[CHUNK-FRAME, CHUNK+FRAME]]
    record = dict(id="sample", samples=CHUNK+FRAME, word_intervals=words,
                  cuts=[dict(cut=CHUNK, **reference_cut(words, CHUNK))])
    turns = []
    for k, encoded, draft in [(0, 48, 47), (1, 2, 2)]:
        start = k*(CHUNK-FRAME)
        turns.append(dict(utt_id="sample", policy="pre_decode_c2", turn_idx=k, is_final_turn=bool(k),
                          end_sample=CHUNK+k*FRAME, new_start_sample=k*CHUNK, received_start_sample=start,
                          carried_samples=k*FRAME, actual_resubmitted_old_frames=k,
                          planned_retain_frames=1-k, raw_slice_start_sample=start, llm_old_end_sample=k*CHUNK,
                          adapted_valid_frames=encoded, encoder_valid_frames=encoded,
                          num_audio_frames_in_turn=encoded, llm_draft_frames=draft,
                          committed_audio_frames=draft, llm_repeated_frames=0))
    assert physical_word_observations(record, turns)["total"] == 1
    for field, bad in (("llm_draft_frames", 48), ("committed_audio_frames", 46),
                       ("encoder_valid_frames", 47), ("llm_repeated_frames", 1)):
        with pytest.raises(ValueError, match="Encoder, draft"):
            physical_word_observations(record, [dict(turns[0], **{field: bad}), turns[1]])

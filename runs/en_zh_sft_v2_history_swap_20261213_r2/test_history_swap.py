import pytest

from diagnostic import audit_native, compare_histories, harvest


def test_native_capture_detects_text_or_token_drift():
    audit = {"accepted_tokens": 1, "accepted_text": "甲"}
    audit_native([[10]], [audit], [audit], lambda ids: {10: "甲", 20: "乙"}[ids[0]], ("accepted_text",))
    with pytest.raises(ValueError, match="tokens"):
        audit_native([[20]], [audit], [audit], lambda ids: "乙", ("accepted_text",))
    with pytest.raises(ValueError, match="Stage A"):
        audit_native([[10]], [{**audit, "accepted_text": "乙"}], [audit], lambda ids: "甲", ("accepted_text",))


def report_row(tokens, stop, margin):
    return {"prior_ids": tokens, "stop": stop, "margin": margin, "winner": 10 if stop else 20}


def test_history_divergence_respects_round_boundaries():
    native = report_row([[1], []], True, 0.5)
    swapped = report_row([[], [1]], False, -0.5)
    assert compare_histories(native, swapped) == (True, "stop_to_write")
    assert compare_histories(native, native) == (False, "stop_to_stop")
    with pytest.raises(ValueError, match="same history"):
        compare_histories(native, {**swapped, "prior_ids": native["prior_ids"]})


def test_harvest_captures_actual_stream_commit_keywords():
    from types import SimpleNamespace

    from diagnostic import ACTION

    committed = []

    def commit(state, adapted_speech_embeds, accepted_token_ids, *, keep_audio_frames, **_kwargs):
        committed.append((state, adapted_speech_embeds, accepted_token_ids, keep_audio_frames))

    model = SimpleNamespace(commit_turn=commit, tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: "甲"))
    audit = dict.fromkeys(ACTION) | {"accepted_tokens": 1, "accepted_text": "甲"}

    def stream(model, waveform, **_kwargs):
        model.commit_turn("state", adapted_speech_embeds=waveform, accepted_token_ids=[20], keep_audio_frames=48)
        return {"prediction": "甲"}, [audit]

    assert harvest(model, {"id": "split"}, {"id": "wav"}, {"id": {"turns": [audit], "prediction": "甲"}}, stream) == {"id": [[20]]}
    assert committed == [("state", "wav", [20], 48)]
    assert model.commit_turn is commit

"""Do not feed interventions back into the observed history."""
from io import StringIO
import json
from types import SimpleNamespace

import pytest
import torch

from stage01.diagnose_fixed18_release import first, probe


def test_first_stop_is_distinct_from_best_body_and_next_write():
    model = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float32, _stop_token_ids=[1],
        tokenizer=SimpleNamespace(decode=lambda ids: str(ids[0])),
        _streaming_user_audio_prompt_embeds=lambda *a, **kw: (torch.ones(1, 1, 2),) * 2,
        llm=lambda **kwargs: SimpleNamespace(logits=torch.tensor([[[0., 3., 2., 1.]]])),
    )
    out = first(model, None, torch.ones(1, 3, 2), True, 3)
    assert out["stop"] and out["chosen"] == 1 and out["best_id"] == 2
    assert out["eos"] > out["best_p"] > out["next_write_p"]


@pytest.mark.parametrize("drift", [False, True])
def test_probe_preserves_frozen_ids_and_merges_only_empty_audio(monkeypatch, drift):
    calls, committed = [], []

    def fake_first(model, past, audio, terminal, lookahead):
        calls.append((audio.shape[1], terminal, lookahead))
        stop = not drift and len(calls) in (1, 3)
        return dict(stop=stop, chosen=151645 if stop else 7, eos=0.125)

    monkeypatch.setattr("stage01.diagnose_fixed18_release.first", fake_first)
    model = SimpleNamespace(
        init_streaming_state=lambda _: SimpleNamespace(past_key_values=None),
        encode_speech_with_raw_states=lambda **kw: (None, torch.zeros(1, kw["cur_samples"] // 320, 2)),
        last_speech_slice={}, commit_turn=lambda **kw: committed.append(kw["accepted_token_ids"]),
        draft_turn=lambda **kw: SimpleNamespace(draft_token_ids=[6], stop_reason=SimpleNamespace(value="eos")),
        tokenizer=SimpleNamespace(decode=lambda *a, **kw: "test"))
    old = [dict(turn_idx=i, new_start_sample=i*15360, end_sample=(i+1)*15360, accepted_ids=ids,
                llm_draft_frames=66 if i else 48, committed_audio_frames=[30, 48, 66][i],
                first_step_stop_prob=0.125) for i, ids in enumerate([[], [], [7]])]
    stream = StringIO()
    if drift:
        with pytest.raises(ValueError, match="First choice"):
            probe(model, torch.zeros(46080), 18, old, stream, "test", 18)
        assert not committed and not stream.getvalue()
        return
    probe(model, torch.zeros(46080), 18, old, stream, "test", 18)
    rows = list(map(json.loads, stream.getvalue().splitlines()))
    assert [x["blank_history"] for x in rows] == [0, 1, 2]
    assert [x["choice_match"] for x in rows] == [True, True, True]
    assert (96, False, 7) in calls and (144, True, 7) in calls
    assert committed == [[], []]
    assert rows[-1]["no_end_ids"] == [6]

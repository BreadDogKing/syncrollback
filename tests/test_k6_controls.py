from types import SimpleNamespace
import pytest
from stage01.k6_controls import frozen_global_fixed, clip_control, check_receipts
from stage01 import open_fulltalk


def test_frozen_carry():
    q = frozen_global_fixed(137, 0) + frozen_global_fixed(188, 137)
    assert q == frozen_global_fixed(325, 0)
    assert sum(q) == 3170 and set(q) == {9, 10}
    assert sum(frozen_global_fixed(325, 0, 10)) == 3250
    assert sorted(clip_control("Shuffle@clip", q, seed=1)) == sorted(q)
    assert sum(clip_control("Uniform@clip", q, seed=1)) == sum(q)


@pytest.mark.parametrize("actual,last", [([1, 3, 5], 0), ([0, 5, 3], 0), ([0, 3, 5], 1)])
def test_bad_receipts(actual, last):
    with pytest.raises(ValueError):
        check_receipts([dict(actual_resubmitted_old_frames=a, R_frames=r, is_final_turn=i == 2)
                        for i, (a, r) in enumerate(zip(actual, [3, 5, last]))])


def test_physical_final_never_compacts(monkeypatch):
    monkeypatch.setattr(open_fulltalk, "compact", lambda state: pytest.fail("final compact"))
    stream = open_fulltalk.FullTalkStream(SimpleNamespace(commit_turn=lambda **kw: None))
    state = SimpleNamespace(past_key_values=SimpleNamespace(get_seq_length=lambda: 8300))
    stream.commit_turn(state=state, physical_final=True, is_final_turn=False)
    assert stream.events == [(8300, 0)]


def test_distinct_null_penalties():
    from stage01.k6_scores import grouped_scores
    x = grouped_scores([dict(ref="一", mt="。", xl=60, xxl=80),
                        dict(ref="二三", mt="", xl=30, xxl=40), dict(ref="", mt="四")])
    assert x["xl_empty_zero"] == 30 and x["xl_nonbody_zero"] == 0
    assert x["xl_ref_weighted"] == 40 and x["excluded"] == {"ref_null": 1}
    assert x["ref_null_chars"] == 1 and x["hyp_null_chars"] == 2


@pytest.mark.parametrize("force_stop", [False, True])
def test_read_only_does_not_change_commits(force_stop):
    import numpy as np
    import torch
    from proposed_modules.fast_doa_observer import FastDOAObserver
    from stage01.k6_observe import ReadOnlyObserver
    from stage01.run_stage1_streaming import stream_single_utterance
    from test_stage01_pipeline_e2e import _build_tiny_backbone
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True

    def stop(_, args, out):
        out.logits[..., model._im_end_id] = 1e5 if force_stop else -1e5

    hook = model.llm.register_forward_hook(stop)
    obs = FastDOAObserver([(layer, head) for layer in range(2) for head in range(3)])
    wrapped = ReadOnlyObserver(model, obs)
    results = []
    try:
        for obj in [model, wrapped]:
            with torch.inference_mode():
                instance, turns = stream_single_utterance(
                    obj, np.zeros(15360 * 2 + 960, dtype=np.float32), utt_id="dev", tgt_lang="zh",
                    policy="fixed_holdback", fixed_quotas=[10, 6], chunk_ms=960,
                    max_new_tokens=3, open_empty=True, natural_end=True, defer_empty=False)
            results.append(({k: v for k, v in instance.items() if k != "elapsed"},
                            [{k: v for k, v in t.items() if k != "turn_compute_ms"} for t in turns]))
    finally:
        hook.remove()
    assert results[0] == results[1]
    assert len(wrapped.rows) == 3
    if force_stop:
        assert all(row["peak"] == [] for row in wrapped.rows)

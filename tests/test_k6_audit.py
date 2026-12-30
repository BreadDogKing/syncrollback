from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stage01.k6_controls import frozen_global_fixed, check_receipts
from stage01.k6_scores import grouped_scores
from stage01.k6_observe import ReadOnlyObserver, five_arms
from stage01.run_stage1_streaming import stream_single_utterance
from stage01.open_fulltalk import FullTalkStream
from test_stage01_pipeline_e2e import _build_tiny_backbone, _FakeStreamingModel


def test_generator_and_weighted_nonbody():
    rows = [dict(ref="甲", mt="ok", xl=80, xxl=64), dict(ref="甲乙", mt="。", xl=65, xxl=90),
            dict(ref="乙", mt="", xl=70, xxl=20), dict(ref="", mt="额外"), dict(ref="丙", mt="字", xl=1)]
    scores = grouped_scores(iter(rows))
    assert scores == grouped_scores(rows)
    assert scores["input_groups"] == 5 and scores["kept"] == 3
    assert scores["hyp_null_chars"] == 1 and scores["ref_null_chars"] == 2
    assert scores["xl_nonbody_zero_ref_weighted"] == 20
    assert scores["xxl_nonbody_zero_ref_weighted"] == 16


@pytest.mark.parametrize("v", [float("nan"), float("inf"), -float("inf"), True])
def test_bad_scores(v):
    with pytest.raises(ValueError):
        grouped_scores([dict(ref="甲", mt="乙", xl=v, xxl=12)])
    with pytest.raises(ValueError):
        grouped_scores([dict(ref="  ", mt="乙", xl=12, xxl=12)])


@pytest.mark.parametrize("bad", [False, -1, 2.0, True])
def test_counts(bad):
    with pytest.raises(ValueError):
        frozen_global_fixed(1, bad)
    with pytest.raises(ValueError):
        frozen_global_fixed(bad, 1)


@pytest.mark.parametrize("bad", [True, -1, 3.0, 36])
def test_fields(bad):
    with pytest.raises(ValueError):
        check_receipts([dict(actual_resubmitted_old_frames=0, R_frames=bad, is_final_turn=False),
                        dict(actual_resubmitted_old_frames=bad, R_frames=0, is_final_turn=True)])


def test_source_proof_required():
    with pytest.raises(ValueError, match="source"):
        stream_single_utterance(_FakeStreamingModel(), np.zeros(15360), utt_id="x", tgt_lang="zh",
                                policy="no_retain", strict_receipts=True, defer_empty=False)


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("natural", [False, True])
def test_end_matrix(monkeypatch, opened, natural):
    import stage01.open_fulltalk as full
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    calls = []

    def commit(**kw):
        calls.append((kw["physical_final"], kw["is_final_turn"]))
        kw["state"].past_key_values = SimpleNamespace(get_seq_length=lambda: 8300)

    monkeypatch.setattr(model, "commit_turn", commit)
    monkeypatch.setattr(full, "compact", lambda s: pytest.fail("final compact"))
    stream = FullTalkStream(model)
    stream_single_utterance(stream, np.zeros(15360), utt_id="x", tgt_lang="zh", chunk_ms=960,
                            policy="no_retain", natural_end=natural, open_empty=opened, max_new_tokens=1,
                            strict_receipts=True, defer_empty=False)
    assert calls == [(True, natural)] and stream.events == [(8300, 0)]


@pytest.mark.parametrize("policy", ["fixed_holdback", "probe_only"])
def test_probe_observation_transparent(policy):
    from proposed_modules.fast_doa_observer import FastDOAObserver
    from test_stage01_pipeline_e2e import _TailTruncationProbe
    model = _build_tiny_backbone()
    obs = ReadOnlyObserver(model, FastDOAObserver([(0, 0)]))
    outputs = []
    for obj in (model, obs):
        _, ts = stream_single_utterance(obj, np.zeros(15360 * 2), utt_id="x", tgt_lang="zh",
                                        policy=policy, probe=_TailTruncationProbe(), chunk_ms=960,
                                        defer_empty=False, max_new_tokens=2)
        outputs.append([{k: v for k, v in t.items() if k != "turn_compute_ms"} for t in ts])
    assert outputs[0] == outputs[1]


def test_null_peak_and_prefix():
    from proposed_modules.backbone_simulsense import DraftTurnOutput
    raw = torch.tensor([[[0., 0.], [0., 1.]]])
    maps = [dict(column_start=0, column_end=2, source_start_frame=0, source_end_frame=2)]
    result = DraftTurnOutput([1, 2], [.3, .5], "ab", None, raw[0], 2, per_head_readback=raw,
                             draft_to_audio_readback=raw[0], audio_column_map=maps)
    model = SimpleNamespace(draft_turn=lambda **kw: result, commit_turn=lambda **kw: None)
    tap = ReadOnlyObserver(model, SimpleNamespace(selected_heads=[(0, 0)]))
    stripped = tap.draft_turn(source_frame_start=0)
    assert stripped.draft_to_audio_attn is stripped.draft_to_audio_readback is stripped.per_head_readback is None
    assert stripped.audio_column_map == [] and result.audio_column_map
    tap.commit_turn(accepted_token_ids=[1])
    assert tap.rows[-1]["peak"] == [None] and tap.rows[-1]["valid_queries"] == []
    assert tap.draft_turn(source_frame_start=0, observer=tap.observer) is result
    maps[0].update(source_start_frame=1, source_end_frame=3)
    with pytest.raises(ValueError, match="source"):
        tap.draft_turn(source_frame_start=1)


@pytest.mark.parametrize("opened", [False, True])
def test_corrupt_source(opened):
    model = _FakeStreamingModel()
    encode = model.encode_speech_with_raw_states

    def shifted(**kwargs):
        raw, adapted = encode(**kwargs)
        model.last_speech_slice = dict(encoder_start_sample=1, raw_start_frame=0, raw_end_frame=raw.shape[1])
        return raw, adapted

    model.encode_speech_with_raw_states = shifted
    with pytest.raises(ValueError, match="source"):
        stream_single_utterance(model, np.zeros(15360), utt_id="x", tgt_lang="zh", chunk_ms=960,
                                policy="no_retain", strict_receipts=True, open_empty=opened, defer_empty=False)


@pytest.mark.parametrize("name", ["Const-R", "FrozenGlobalFixed@dev", "Replay@full",
                                  "Uniform@clip", "Shuffle@clip"])
def test_control_identity(name, tmp_path, monkeypatch):
    import stage01.run_stage1_streaming as runner
    model = _build_tiny_backbone()
    monkeypatch.setattr(runner, "load_wav_segment", lambda *a, **kw: np.zeros(15360 * 3))
    kwargs = {}
    if name not in ("Const-R", "FrozenGlobalFixed@dev"):
        kwargs.update(fixed_quotas_by_id={"x": [3, 7], "y": [6, 9]}, fixed_schedule_arm="full")
    seed = 34 if name == "Shuffle@clip" else None
    summary = runner.run_stage1_dataset(
        model=model, records=[dict(id=i, natural_end=False, wav_path=i) for i in ("y", "x")],
        output_dir=tmp_path, policy="fixed_holdback", tgt_lang="zh", chunk_ms=960, max_new_tokens=1,
        budget_control=name, budget_seed=seed, cut_offset=40, manifest_offset=5, **kwargs)
    assert summary["budget_control"] == summary["fixed_schedule_name"] == name
    assert summary["source_verified"] is True
    a, b = summary["budget_manifest"]
    assert (a["utt_id"], b["utt_id"], a["cut_offset"], b["cut_offset"]) == ("y", "x", 40, 42)
    assert b["seed"] == (40 if seed is not None else None)


def test_limit_and_revocation_are_separate():
    from stage01.k6_guards import restrict_tail

    def apply(status, weight, protect=False, revoke=False):
        unit = SimpleNamespace(weight=weight)
        state = SimpleNamespace(history=[([unit],)], intervals=lambda: [(22, 41, status)])
        audit = dict(truncated_suffix=[1] if revoke else [], clause_pause_flushed=False,
                     risk_evidence=[dict(risky=True, interval=[23, 41])],
                     coverage_update=dict(observer_abstain=False),
                     selection=dict(retention={}), R_frames=35, keep_audio_frames=13)
        restrict_tail(audit, state, acoustic=7, end=48, limit=12, protect_only=protect)
        assert audit["keep_audio_frames"] + audit["R_frames"] == 48
        return audit["R_frames"]

    assert apply("UNCOVERED", 0) == apply("UNKNOWN", 1) == apply("OPEN_TAIL", 1) == 7
    assert apply("UNCOVERED", 1) == 19
    assert apply("UNCOVERED", 1, True) == 7
    assert apply("UNKNOWN", 0, True, True) == 19


def test_unique_speech_debt_and_legal_body():
    from stage01.k6_guards import SpeechDebt, BodyRecovery
    tokens = ["<eos>", "。", "字", "�a", "<special>"]
    tok = SimpleNamespace(all_special_ids=[4], get_vocab=lambda: dict(zip(tokens, range(5))),
                          decode=lambda ids, **kw: tokens[ids[0]])
    debt = SpeechDebt(BodyRecovery(4, .2, .1, .6), tok, [0])
    assert not debt.observe(0, [1, 1, 1], final=False)
    assert not debt.observe(1, [1, 1, 0], final=False)
    assert debt.active == 3
    assert debt.observe(2, [1, 0, 1], final=False)
    p = torch.tensor([.4, .29, .21, .05, .05])
    assert debt.choose(p, .4)[0] == 2
    assert debt.choose(p, .9)[0] is None
    assert debt.choose(torch.tensor([.4, .4, .01, .1, .09]), .4)[0] is None
    assert not debt.observe(5, [0, 0], final=False)
    assert not debt.observe(7, [1], final=True)
    debt.committed("。")
    assert debt.active == 5
    debt.committed("字")
    assert debt.active == 0


@torch.inference_mode()
def test_anchor_preserves_body_and_whole_open_group():
    from test_open_fulltalk import commit
    from stage01.open_fulltalk import compact
    model = _build_tiny_backbone()
    state = model.init_streaming_state("zh")
    commit(model, state, 8, [6])
    for _ in range(9):
        commit(model, state, 8, [])
    commit(model, state, 8, [])
    commit(model, state, 8, [7])
    spans = list(state.turn_spans)
    total = int(state.past_key_values.get_seq_length())
    removed = spans[10].turn_start - spans[1].turn_start
    old = list(state.past_key_values)
    assert compact(state, total-1, total-removed, body_turns={0, 11}) == removed
    assert [s.source_turn_index for s in state.turn_spans] == [0, 10, 11]
    for before, after in zip(old, state.past_key_values, strict=True):
        for x, y in zip(before, after, strict=True):
            assert torch.equal(torch.cat([x[:, :, :spans[1].turn_start], x[:, :, spans[10].turn_start:]], 2), y)


@torch.inference_mode()
def test_recovery_is_opt_in_and_never_blocks_later_eos():
    from stage01.k6_guards import BodyRecovery
    from stage01.open_fulltalk import run_fulltalk
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    model.tokenizer.all_special_ids = [0, 1, 2]
    model.tokenizer.get_vocab = lambda: {"eos": 2, "letter": 7}

    def ambiguous_stop(_, args, out):
        out.logits.fill_(-100)
        out.logits[..., 2] = 1.
        out.logits[..., 7] = .9

    class Probe:
        def predict_probs(self, raw):
            one = torch.ones(1, raw.shape[1])
            return one * 0, one * 0, one

    detector = SimpleNamespace(mode="balanced", predict=lambda _: [9])
    hook = model.llm.register_forward_hook(ambiguous_stop)
    try:
        for config in (None, BodyRecovery(90, .4, .2, .6)):
            _, turns, _ = run_fulltalk(model, np.zeros(15360*3), utt_id="x", open_empty=True,
                                       detector=detector, probe=Probe(), body_recovery=config,
                                       natural_end=False)
            assert [t["accepted_ids"] for t in turns] == [[], [7] if config else [], []]
            if config:
                assert turns[1]["unique_active_backlog"] == 96
                assert turns[1]["recovery_body_mass"] > .4
                assert turns[1]["initial_stop_overridden"]
                assert not turns[2]["recovery_eligible"]
    finally:
        hook.remove()


@pytest.mark.parametrize("rate,explicit,mode", [(8000, True, "balanced"), (16000, False, "balanced"),
                                                 (16000, True, "other"), (16000, True, None)])
def test_five_arm_requirements(rate, explicit, mode):
    model = SimpleNamespace(sample_rate=rate, explicit_end_of_speech=explicit)
    with pytest.raises(ValueError):
        five_arms(model, np.zeros(960), utt_id="x", probe=object(),
                  detector=SimpleNamespace(mode=mode) if mode else None, natural_end=True)


@torch.inference_mode()
def test_five_arm_crop(monkeypatch):
    from stage01 import k6_observe
    from test_stage01_pipeline_e2e import _TailTruncationProbe
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    monkeypatch.setattr(k6_observe, "DEFAULT_READBACK_HEADS", [(i, j) for i in range(2) for j in range(3)])
    detector = SimpleNamespace(mode="balanced", predict=lambda _: [10])

    def stop(_, args, out):
        out.logits[..., model._im_end_id] = 1e5

    handle = model.llm.register_forward_hook(stop)
    try:
        arms = five_arms(model, np.zeros(15360 + 640), utt_id="x", probe=_TailTruncationProbe(),
                         detector=detector, natural_end=False)
    finally:
        handle.remove()
    assert set(arms) == {"full", "hold", "c2", "Replay@full", "Uniform@clip"}
    for arm in arms.values():
        last = arm["turns"][-1]
        assert last["source_verified"] and last["is_final_turn"] and not last["end_of_speech_prompt"]
        assert last["R_frames"] == 0 and last["actual_resubmitted_old_frames"] == 10


def test_integer_receipt_alias_and_whole_deferral():
    first = dict(actual_resubmitted_old_frames=0, R_frames=48, defer_empty=True, is_final_turn=False,
                 deferred_empty_frames=48, encoder_valid_frames=48, committed_audio_frames=0, accepted_ids=[])
    last = dict(actual_retained_frames=48, R_frames=0, is_final_turn=True)
    check_receipts([first, last])
    with pytest.raises(ValueError):
        check_receipts([first, dict(last, actual_retained_frames=48.)])
    with pytest.raises(ValueError):
        check_receipts([dict(first, committed_audio_frames=1), last])

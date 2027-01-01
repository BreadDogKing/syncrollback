from __future__ import annotations

import numpy as np
import torch

from proposed_modules.coverage_state import (
    AudioColumnMap,
    CandidateWordSpan,
    CoverageState,
)
from proposed_modules.fast_doa_observer import FastDOAObserver


def test_readback_rows_exclude_prefill_and_map_visible_audio_spans():
    observer = FastDOAObserver([(0, 0)])
    observer.start_turn(
        2, 4,
        audio_spans=[
            dict(kv_start=0, kv_end=2, source_start_frame=10, source_end_frame=12,
                 turn_index=0, version=0),
            dict(kv_start=2, kv_end=4, source_start_frame=12, source_end_frame=14,
                 turn_index=1, version=1),
        ],
    )
    observer._step_head_attns[(0, 0)] = [
        torch.tensor([0.8, 0.1, 0.05, 0.05]),
        torch.tensor([0.1, 0.2, 0.6, 0.1]),
        torch.tensor([0.2, 0.2, 0.1, 0.5]),
    ]
    current = observer.collect_draft_to_audio_attention(2)
    mean, per_head, maps = observer.collect_draft_readback(2)
    torch.testing.assert_close(current, torch.tensor([[.6, .1], [.1, .5]]))
    torch.testing.assert_close(mean, torch.tensor([[.1, .2, .6, .1], [.2, .2, .1, .5]]))
    assert per_head.shape == (1, 2, 4)
    assert [(m["column_start"], m["column_end"], m["source_start_frame"], m["version"])
            for m in maps] == [(0, 2, 10, 0), (2, 4, 12, 1)]
    assert not observer.observer_abstain


def test_readback_missing_rows_abstains_without_copying_last_row():
    observer = FastDOAObserver([(0, 0)])
    observer.start_turn(1, 3)
    observer._step_head_attns[(0, 0)] = [torch.tensor([.2, .3, .5])]
    matrix = observer.collect_draft_to_audio_attention(2)
    assert observer.observer_abstain
    assert matrix.shape == (2, 2) and torch.count_nonzero(matrix) == 0


def test_empty_turn_has_only_prefill_row_and_zero_readback_rows():
    observer = FastDOAObserver([(0, 0)])
    observer.start_turn(1, 3)
    observer._step_head_attns[(0, 0)] = [torch.tensor([.2, .3, .5])]
    matrix = observer.collect_draft_to_audio_attention(0)
    assert matrix.shape == (0, 2)
    assert not observer.observer_abstain


def test_coverage_uses_only_accepted_prefix_and_keeps_semantics_unknown():
    state = CoverageState(theta_low=.1, theta_high=.5)
    rows = np.array([[.05, .05, .1, .4, .4], [.1, .1, .1, .3, .4], [.5, .1, .1, .1, .2]])
    per_head = np.stack([rows, rows])
    result = state.update_from_readback(
        turn_index=0, draft_token_ids=[11, 12, 13], accepted_token_ids=[11, 12],
        token_texts=["▁word", "piece", "."], readback=rows, per_head_readback=per_head,
        column_maps=[AudioColumnMap(0, 5, 20, 25, 0, 0)],
        candidates=[CandidateWordSpan(23, 25)],
        reencoded_intervals=[], observer_abstain=False,
    )
    assert result["committed_token_count"] == 2
    assert len(state.committed_text) == 2
    assert state.cells[23].association.contributions
    assert all(c.accepted_token_ids == (11, 12) or c.accepted_token_ids == (11,)
               for c in state.cells[23].association.contributions)
    assert state.semantic_status == "UNKNOWN"
    assert result["semantic_status"] == "UNKNOWN"


def test_coverage_decay_open_tail_and_contiguous_suffix_barrier():
    state = CoverageState(gamma=.5, theta_low=.1, theta_high=.5)
    rows = np.array([[.0, .0, .1, .4, .5]])
    maps = [AudioColumnMap(0, 5, 0, 5, 0, 0)]
    state.update_from_readback(
        turn_index=0, draft_token_ids=[1], accepted_token_ids=[1], token_texts=["word"],
        readback=rows, per_head_readback=np.stack([rows, rows]), column_maps=maps,
        candidates=[CandidateWordSpan(3, 5)], reencoded_intervals=[],
    )
    before = state.cells[3].confidence
    state.update_from_readback(
        turn_index=1, draft_token_ids=[], accepted_token_ids=[], token_texts=[],
        readback=np.zeros((0, 5)), per_head_readback=np.zeros((2, 0, 5)), column_maps=maps,
        candidates=[CandidateWordSpan(3, 5, open_tail=True)], reencoded_intervals=[(3, 4)],
    )
    assert state.cells[3].state == "OPEN_TAIL"
    assert np.isclose(state.cells[3].confidence, before*.5)
    state.cells[3].state = "COVERED"
    state.cells[5] = state.cells.pop(3)
    state.cells[5].start_frame = 5
    state.cells[5].end_frame = 10
    state.cells[10] = type(state.cells[5])(10, 15, state="UNCOVERED")
    state.cells[0] = type(state.cells[5])(0, 4, state="UNCOVERED")
    frames, gaps = state.suggested_tail(15, max_frames=35)
    assert frames == 5 and gaps == [(0, 4)]


def test_unmapped_audio_columns_cannot_update_association():
    state = CoverageState()
    rows = np.array([[0., 0., .2, .8]])
    result = state.update_from_readback(
        turn_index=0, draft_token_ids=[7], accepted_token_ids=[7], token_texts=["word"],
        readback=rows, per_head_readback=None,
        column_maps=[AudioColumnMap(0, 4, None, None, 0, 0)],
        candidates=[CandidateWordSpan(0, 4)], reencoded_intervals=[], observer_abstain=False,
    )
    assert result["observer_abstain"]
    assert state.cells[0].confidence == 0
    assert state.cells[0].state == "UNKNOWN"


def test_time_map_is_preserved_when_recent_kv_spans_are_remapped():
    from transformers.cache_utils import DynamicCache
    from proposed_modules.sync_rollback_processor import TurnKVSpan, prune_raw_kv_audio_drop_text_keep

    cache = DynamicCache()
    for layer in range(2):
        cache.update(torch.randn(1, 2, 90, 4), torch.randn(1, 2, 90, 4), layer)
    spans = [TurnKVSpan(i*15, (i*15, i*15+8), (i*15+8, i*15+12),
                        (100+i*10, 108+i*10), i, i) for i in range(5)]
    _, retained = prune_raw_kv_audio_drop_text_keep(
        cache, 10, spans, keep_recent_audio_turns=3)
    assert [x.source_frame_span for x in retained] == [(120, 128), (130, 138), (140, 148)]
    assert [x.source_version for x in retained] == [2, 3, 4]
    assert [x.audio_span[0] for x in retained] == sorted(x.audio_span[0] for x in retained)


def test_late_readback_drift_decay_and_long_word_persistence():
    state = CoverageState(gamma=.5)

    def step(candidates, peak=None, changes=(), start=0):
        ids = [] if peak is None else [7]
        rows = np.zeros((len(ids), 48-start))
        if ids:
            rows[0, peak-start] = .9
        state.update_from_readback(
            turn_index=len(state.history), draft_token_ids=ids, accepted_token_ids=ids,
            token_texts=["词"]*len(ids), readback=rows, per_head_readback=rows[None],
            column_maps=[AudioColumnMap(0, 48-start, start, 48, 0, 0)],
            candidates=candidates, reencoded_intervals=changes)

    step([CandidateWordSpan(0, 7), CandidateWordSpan(9, 23)], 11)
    assert state.cells[9].state == "UNKNOWN" and not state.cells[9].past_mid
    step([])
    assert state.cells[9].state == "UNKNOWN"
    step([CandidateWordSpan(26, 33)], 3)
    assert state.cells[0].state == "COVERED"
    step([CandidateWordSpan(10, 24)], changes=[(10, 22)])
    assert list(state.cells) == [0, 9, 26]
    assert np.isclose(state.cells[9].confidence, .425)
    step([], 21)
    assert state.cells[9].past_mid and state.cells[9].state == "COVERED"
    step([], start=26)
    assert state.cells[9].past_mid and state.cells[9].state == "COVERED"
    assert state.suggested_tail(34) == (8, [])
    assert state.suggested_tail(63) == (0, [])


def test_no_budget_inferred_split_and_global_mfa():
    from stage01.archive_coverage import mfa_segments, online_segments

    assert mfa_segments([[0, 320], [320*57, 320*99]], 96) == [(0, 1, False), (57, 96, True)]
    assert online_segments([1.]*48, set(), [1.]*48, split_peak=31) == [(0, 48, True)]
    assert online_segments([1.]*48, {21}, [1.]*48, split_peak=21) == [
        (0, 21, False), (21, 48, True)]


def test_empty_switch_and_closed_tail_safety_controls():
    from proposed_modules.fast_doa_observer import coordinate_semantic_turn

    def decide(prob=None, mass=.8, **kwargs):
        n = int(prob is not None)
        mat = np.zeros((n, 48))
        mat[:, 45] = mass
        return coordinate_semantic_turn(
            CoverageState(), policy="sync_rollback_full", turn_index=0, source_start=0, old_end=0,
            activity=[0.]*38+[1.]*9+[0.], unfinished=[0.]*48, onsets=[38], acoustic_frames=0,
            draft_ids=[1]*n, probabilities=[prob]*n, parts=[""]+["译"]*n, readback=mat,
            per_head=mat[None], maps=[AudioColumnMap(0, 48, 0, 48, 0, 0)],
            stop_reason="eos", first_step_stop_prob=.8, **kwargs)
    assert decide()["R_frames"] == 0
    assert decide(empty_policy="E1")["R_frames"] == 10
    assert decide(empty_policy="E2", tau_hes=.3)["R_frames"] == 0
    assert decide(empty_policy="E2", tau_hes=.1)["R_frames"] == 10
    assert decide(.9)["accepted_prefix"] == [1]
    assert decide(.1, .01)["accepted_prefix"] == [1]
    assert decide(.1, final=True)["R_frames"] == 0
    assert decide(.1)["all_draft_truncated"] and decide(.1)["R_frames"] == 10


def test_mixed_cut_checks_closed_uncertain_word_left_of_half_word_suffix():
    from proposed_modules.fast_doa_observer import coordinate_semantic_turn

    def decide(closed_probability, *, split_at_ch0, draft_half_word):
        activity = [0.0] * 38 + [1.0] * 10
        unfinished = [0.0] * 46 + [0.6, 0.7]
        onsets = [46] if split_at_ch0 else []
        draft_ids = [1, 2] if draft_half_word else [1]
        rows = np.zeros((len(draft_ids), 48), dtype=np.float32)
        rows[0, 44] = 1.0  # trolley is acoustically complete before the half-word tail
        if draft_half_word:
            rows[1, 47] = 1.0  # the draft suffix also reaches the unfinished p-
        return coordinate_semantic_turn(
            CoverageState(), policy="sync_rollback_full", turn_index=0,
            source_start=0, old_end=0, activity=activity, unfinished=unfinished,
            onsets=onsets, acoustic_frames=2, draft_ids=draft_ids,
            probabilities=[closed_probability, *([0.99] if draft_half_word else [])],
            parts=["", "手推车"] + (["手推车问"] if draft_half_word else []),
            readback=rows,
            per_head=rows[None, :, :],
            maps=[AudioColumnMap(0, 48, 0, 48, 0, 0)],
            stop_reason="eos", first_step_stop_prob=0.1,
        )

    for split_at_ch0 in (False, True):
        for draft_half_word in (False, True):
            low = decide(.1, split_at_ch0=split_at_ch0, draft_half_word=draft_half_word)
            high = decide(.9, split_at_ch0=split_at_ch0, draft_half_word=draft_half_word)
            assert low["accepted_prefix"] == []
            assert low["all_draft_truncated"]
            assert low["R_frames"] >= 10  # retain the closed word and the two-frame half-word
            assert low["R_frames"] <= 35
            assert any(row["reason"] == "closed_uncertain" and row["interval"] == [38, 46]
                       for row in low["risk_evidence"])
            assert high["accepted_prefix"] == [1]
            assert high["truncated_suffix"] == ([2] if draft_half_word else [])
            if draft_half_word:
                assert any(row["reason"] == "OPEN_TAIL" and row["interval"] == [46, 48]
                           for row in high["risk_evidence"])


def test_full_stream_matches_independent_saved_inputs_and_receipts():
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from stage01.run_stage1_streaming import stream_single_utterance
    from stage01.archive_coverage import replay_semantic_turns
    from stage01.stage1_sharding import summarize_stage1_run

    # Independent synthetic fixture. Rows are in source coordinates with a prior
    # KV block followed by the carried tail plus 48 new frames.
    fixtures = []
    expected = [
        ([1, 2], [.9, .99], [1], 9, 0, "OPEN_TAIL"),
        ([1, 3], [.9, .12], [1], 0, 8, "UNCOVERED"),
        ([3], [.12], [], 0, 35, "UNCOVERED"),
        ([], [], [], 0, 0, "UNCOVERED"),
        ([3], [.12], [3], 0, 0, "COVERED"),
    ]
    for i, (ids, probs, accepted, a, e, status) in enumerate(expected):
        start = i*48 - (sum(expected[i-1][3:5]) if i else 0)
        end = (i+1)*48
        spans = [(0, start), (start, end)] if start else [(0, end)]
        maps = [dict(column_start=x, column_end=y, source_start_frame=x, source_end_frame=y,
                     turn_index=j, version=j) for j, (x, y) in enumerate(spans)]
        mat = np.zeros((8, len(ids), end), dtype=np.float32)
        if len(ids) == 2:
            mat[:, 0, end-39] = .85
        if ids:
            mat[:, -1, end-2] = .9
        length = end-start
        fixtures.append(dict(
            turn_index=i, source_start=start, old_end=i*48, activity=[0.]*(length-48)+[1.]*12+
            [0.]*28+[1.]*8, unfinished=[0.]*(length-1)+[float(i == 0)], onsets=[length-8],
            acoustic_frames=a, draft_ids=ids, probabilities=probs, parts=[""]+[
                "".join("甲乙丙"[t-1] for t in ids[:k+1]) for k in range(len(ids))],
            per_head=mat.tolist(), maps=maps, stop_reason="eos", first_step_stop_prob=.1, final=i==4))

    class Model:
        sample_rate, samples_per_frame, device = 16000, 320, torch.device("cpu")
        tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join("甲乙丙"[t-1] for t in ids))
        index = 0

        def init_streaming_state(self, lang):
            return {}

        def encode_speech_with_raw_states(self, context_wav, cur_samples):
            return (torch.zeros(1, cur_samples//320, 8),)*2

        def predict_probs(self, raw):
            f = fixtures[self.index]
            onset = torch.zeros(1, raw.shape[1])
            onset[0, -8] = .99
            return onset, torch.tensor([f["unfinished"]]), torch.tensor([f["activity"]])

        def draft_turn(self, state, adapted_speech_embeds, source_frame_start, **kw):
            f = fixtures[self.index]
            assert source_frame_start == f["source_start"]
            n = adapted_speech_embeds.shape[1]
            heads = torch.tensor(f["per_head"]).reshape(8, len(f["draft_ids"]), (self.index+1)*48)
            return SimpleNamespace(
                draft_token_ids=f["draft_ids"], draft_token_probs=f["probabilities"],
                draft_to_audio_attn=heads.mean(0)[:, -n:], stop_reason=SimpleNamespace(value="eos"),
                num_audio_frames_in_turn=n, per_head_readback=heads, draft_to_audio_readback=heads.mean(0),
                audio_column_map=f["maps"], first_step_stop_prob=.1, observer_abstain=False)

        def commit_turn(self, accepted_token_ids, keep_audio_frames, adapted_speech_embeds, **kw):
            _, _, ids, a, e, _ = expected[self.index]
            assert accepted_token_ids == ids and keep_audio_frames == adapted_speech_embeds.shape[1]-a-e
            self.index += 1

    model = Model()
    policy = "sync_rollback_full"
    _, live = stream_single_utterance(
        model, np.zeros(5*15360, dtype=np.float32), policy=policy, tgt_lang="zh",
        utt_id="synthetic", chunk_ms=960, probe=model, observer=object(),
        enable_external_tail_truncation=True, defer_empty=False)
    offline = list(replay_semantic_turns(json.loads(json.dumps(fixtures)), policy=policy))
    receipts = []
    for i, (row, replay, exp) in enumerate(zip(live, offline, expected, strict=True)):
        ids, _, prefix, a, e, status = exp
        for k, value in replay.items():
            assert row["coverage_state"][k] == value, (i, k)
            if k in row and k != "coverage_state":
                assert row[k] == value
        assert replay["accepted_prefix"] == prefix
        assert (row["a_frames"], row["e_frames"], row["R_frames"]) == (a, e, a+e)
        assert row["immediate_eos_wait"] == (i == 3)
        assert row["empty_committed_turn"] == (i in (2, 3))
        assert row["all_draft_truncated"] == (i == 2)
        cells = replay["coverage_state"]["cells"]
        assert cells[-1]["state"] == status
        if i < 4:
            assert not cells[-1]["contributions"]
        receipts.append(dict(turn=i, raw=ids, accepted=prefix, a=a, e=e, R=a+e,
                             risk=replay["risk_evidence"], cells=[
                                 [c["start_frame"], c["end_frame"], c["state"], c["confidence"],
                                  c["past_mid"]] for c in cells],
                             **{k:row[k] for k in ("immediate_eos_wait", "all_draft_truncated",
                                                   "empty_committed_turn")}))
    stats = summarize_stage1_run([{"id":"synthetic"}], live, policy=policy,
                                 tgt_lang="zh", chunk_ms=960, peak_mem_gb=0)
    assert [stats[k+"_count"] for k in ("immediate_eos_wait","all_draft_truncated",
                                       "empty_committed_turn")] == [1, 1, 2]
    path = Path(__file__).with_name("synthetic_coverage_receipts.json")
    assert receipts == json.loads(path.read_text())


def test_observer_preserves_fp32_inside_mixed_precision():
    observer = FastDOAObserver([(0, 0)])
    observer.start_turn(0, 17)
    g = torch.Generator().manual_seed(17)
    q = torch.randn(1, 1, 1, 64, generator=g).bfloat16()
    k = torch.randn(1, 1, 17, 64, generator=g).bfloat16()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        observer.record_rotated_qk(0, q, k, 1/8)
    ref = torch.softmax(k[0, 0].double().mv(q[0, 0, 0].double())/8, dim=0)
    got = observer._step_head_attns[0, 0][0]
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.double(), ref, atol=1e-6, rtol=0)


def test_penultimate_is_diagnostic_and_unreachable_word_cannot_trigger_truncation():
    from proposed_modules.fast_doa_observer import coordinate_semantic_turn

    def decide(start, acoustic):
        mat = np.zeros((1, 48))
        mat[0, 38] = 1.
        return coordinate_semantic_turn(
            CoverageState(), policy="sync_rollback_full", turn_index=0,
            source_start=0, old_end=0, activity=[0.]*start+[1.]*(48-start),
            unfinished=[0.]*47+[float(bool(acoustic))], onsets=[45], acoustic_frames=acoustic,
            draft_ids=[1], probabilities=[.1], parts=["", "甲"], readback=mat, per_head=mat[None],
            maps=[AudioColumnMap(0,48,0,48,0,0)], stop_reason="eos", first_step_stop_prob=.1)
    assert decide(30, 0)["accepted_prefix"] == [1]
    assert decide(30, 0)["penultimate_closed_risk"]
    assert decide(12, 3)["accepted_prefix"] == [1]
    assert decide(13, 3)["all_draft_truncated"] and decide(13, 3)["R_frames"] == 35

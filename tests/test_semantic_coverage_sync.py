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

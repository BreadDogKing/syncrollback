"""Offline association diagnostics for unpruned, no-retain prefix archives.

All frame intervals are half-open, with a single time origin at the start
of the source utterance. No reference or semantic labels enter the C2 rule.
"""
from __future__ import annotations

import math
from proposed_modules.coverage_state import (
    Unit, association, budget, cosine, empty_extension, online_segments, suffix, units,
)


def mfa_segments(intervals, n):
    return [(a//320, min(n, math.ceil(b/320)), b > n*320)
            for a, b in intervals if a < n*320 and a < b]


def replay_semantic_turns(turns, *, state_options=None, **options):
    """Replay saved source-mapped per-head Readback with no model or reference labels."""
    import numpy as np
    from proposed_modules.coverage_state import AudioColumnMap, CoverageState
    from proposed_modules.fast_doa_observer import coordinate_semantic_turn

    state = CoverageState(**(state_options or {}))
    for raw in turns:
        row = dict(raw)
        maps = [AudioColumnMap(**m) for m in row.pop("maps")]
        matrix = row.pop("per_head")
        heads = np.asarray(matrix, dtype=np.float32) if matrix is not None else None
        if heads is not None:
            heads = heads.reshape(len(heads), len(row["draft_ids"]), max(m.column_end for m in maps))
        yield coordinate_semantic_turn(state, maps=maps, per_head=heads,
                                       readback=None if heads is None else heads.mean(0), **row, **options)

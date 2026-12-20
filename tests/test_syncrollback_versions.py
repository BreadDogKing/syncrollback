from types import SimpleNamespace

import numpy as np

from proposed_modules.coverage_state import CandidateWordSpan, Unit
from proposed_modules.fast_doa_observer import _risk_suffix_v3, _split_tail_total


def make_unit(text, peak, start, end, *, weight=1.0, mass=1.0):
    distribution = np.zeros(60, dtype=np.float64)
    distribution[peak] = mass
    return Unit(distribution, weight, peak, (0,), mass, 0.0), ["", text]


def test_split_scores_five_field_history_as_read_only_pairs():
    unit = Unit(np.eye(1, 60, 40, dtype=np.float64)[0], 1.0, 40, (0,), 1.0, 0.0)
    batch = [unit]
    state = SimpleNamespace(
        history=[(batch, ((0, 48),), (17,), 0, 1)],
        gamma=.7,
        e_max=.85,
        theta_low=.2,
        theta_high=.6,
        cells={},
        suggested_tail=lambda end, max_frames: (35, []),
    )
    candidates = [CandidateWordSpan(20, 60, True)]

    retained, split = _split_tail_total(state, candidates, 60, 40, 35, False, 30)

    assert split is True
    assert 0 <= retained <= 35
    assert state.history == [(batch, ((0, 48),), (17,), 0, 1)]
    assert state.cells == {}


def test_v3_closed_scan_runs_after_open_tail_segment_misses():
    unit, parts = make_unit("核心", 50, 25, 55)
    unit.distribution[50] = .6
    state = SimpleNamespace(cells={})
    candidates = [SimpleNamespace(start_frame=20, end_frame=60, open_tail=True)]

    accepted, evidence, _, details = _risk_suffix_v3(
        state, [unit], candidates, 60, 5, [.1], .5, False, parts)

    assert accepted == 0
    assert [row["reason"] for row in evidence] == ["OPEN_TAIL", "closed_uncertain"]
    assert evidence[0]["risky"] is False
    assert evidence[0]["interval"] == [55, 60]
    assert evidence[1]["interval"] == [25, 55]
    assert evidence[1]["scan_interval"] == [25, 55]
    assert details["new_checks"][-1]["risky"] is True


def test_v3_particle_lookback_truncates_core_and_particle_together():
    core_distribution = np.zeros(60, dtype=np.float64)
    core_distribution[48:54] = .1
    particle_distribution = np.zeros(60, dtype=np.float64)
    particle_distribution[55:60] = .1
    core = Unit(core_distribution, 1.0, 50, (0,), .6, 0.0)
    particle = Unit(particle_distribution, 0.0, 57, (1,), .5, 0.0)
    state = SimpleNamespace(cells={})
    candidates = [SimpleNamespace(start_frame=20, end_frame=60, open_tail=True)]

    accepted, evidence, _, details = _risk_suffix_v3(
        state, [core, particle], candidates, 60, 0, [.1, .1], .5, False,
        ["", "核心", "核心的"])

    assert accepted == 0
    assert evidence[0]["rows"] == [0]
    assert details["particle_lookback"] == [{
        "particle": "的", "particle_rows": [1], "core": "核心", "core_rows": [0],
        "core_risky": True, "action": "truncate_suffix"}]


def test_v3_window_conflict_abstains_when_full_segment_has_an_anchor():
    distribution = np.zeros(60, dtype=np.float64)
    distribution[10] = .4
    distribution[40] = .4
    unit = Unit(distribution, 1.0, 10, (0,), .8, 0.0)
    state = SimpleNamespace(cells={})
    candidates = [SimpleNamespace(start_frame=0, end_frame=60, open_tail=True)]

    accepted, evidence, _, details = _risk_suffix_v3(
        state, [unit], candidates, 60, 0, [.1], .5, False, ["", "核心"])

    assert accepted == 1
    assert evidence == []
    assert len(details["conflict_abstentions"]) == 1
    conflict = details["conflict_abstentions"][0]
    assert conflict["total_outside_window_share"] == .4
    assert conflict["original_segment_outside_window_share"] == .4
    assert conflict["action"] == "keep_existing_right_truncation"

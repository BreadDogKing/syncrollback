import pytest

from stage01.open_empty import transition


def test_default_is_exactly_closed():
    state = transition(open_empty=False, max_open_empty_turns=8, open_streak=0,
                       turn_is_open=False, is_final_turn=False, is_empty_turn=True)
    assert state == transition(open_empty=False, max_open_empty_turns=0, open_streak=0,
                               turn_is_open=False, is_final_turn=False, is_empty_turn=True)
    assert (state.write_prefix, state.stay_open, state.next_open_streak,
            state.next_turn_is_open) == (True, False, 0, False)


def test_first_empty_opens_and_next_empty_does_not_duplicate_prefix():
    first = transition(open_empty=True, max_open_empty_turns=8, open_streak=0,
                       turn_is_open=False, is_final_turn=False, is_empty_turn=True)
    second = transition(open_empty=True, max_open_empty_turns=8,
                        open_streak=first.next_open_streak,
                        turn_is_open=first.next_turn_is_open,
                        is_final_turn=False, is_empty_turn=True)
    assert (first.write_prefix, first.stay_open, first.next_open_streak) == (True, True, 1)
    assert (second.write_prefix, second.stay_open, second.next_open_streak) == (False, True, 2)


def test_ninth_empty_turn_closes():
    state = transition(open_empty=True, max_open_empty_turns=8, open_streak=8,
                       turn_is_open=True, is_final_turn=False, is_empty_turn=True)
    assert (state.write_prefix, state.stay_open, state.next_open_streak,
            state.next_turn_is_open) == (False, False, 0, False)


@pytest.mark.parametrize("final,empty", [(True, True), (True, False), (False, False)])
def test_final_or_nonempty_closes_and_resets(final, empty):
    state = transition(open_empty=True, max_open_empty_turns=8, open_streak=3,
                       turn_is_open=True, is_final_turn=final, is_empty_turn=empty)
    assert state.write_prefix is False
    assert state.stay_open is False
    assert state.next_open_streak == 0 and state.next_turn_is_open is False


def test_size_zero_does_not_change_state_rule():
    # Frame size is handled by callers. The state transition never depends on it.
    state = transition(open_empty=True, max_open_empty_turns=8, open_streak=1,
                       turn_is_open=True, is_final_turn=False, is_empty_turn=True)
    assert state.stay_open and not state.write_prefix


def test_invalid_limits_rejected():
    with pytest.raises(ValueError):
        transition(open_empty=True, max_open_empty_turns=-1, open_streak=0,
                   turn_is_open=False, is_final_turn=False, is_empty_turn=True)

"""Shared Open-Empty state transitions for teacher forcing and streaming Raw-KV."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class OpenEmptyTransition:
    write_prefix: bool
    stay_open: bool
    next_open_streak: int
    next_turn_is_open: bool


def transition(*, open_empty: bool, max_open_empty_turns: int,
                open_streak: int, turn_is_open: bool,
                is_final_turn: bool, is_empty_turn: bool) -> OpenEmptyTransition:
    if max_open_empty_turns < 0:
        raise ValueError("max_open_empty_turns must be nonnegative")
    if open_streak < 0:
        raise ValueError("open_streak must be nonnegative")
    write_prefix = not turn_is_open
    stay_open = bool(
        open_empty and max_open_empty_turns > 0 and not is_final_turn
        and is_empty_turn and open_streak + 1 <= max_open_empty_turns
    )
    return OpenEmptyTransition(
        write_prefix=write_prefix,
        stay_open=stay_open,
        next_open_streak=open_streak + 1 if stay_open else 0,
        next_turn_is_open=stay_open,
    )

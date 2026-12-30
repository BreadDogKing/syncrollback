"""Explicit causal and retrospective development budget controls."""
from fractions import Fraction
from random import Random


def frozen_global_fixed(cuts: int, offset: int, mean=Fraction(3170, 325)) -> list[int]:
    """Carry fractional credit across utterances in a fixed manifest order."""
    rate = Fraction(mean)
    if min(offset, cuts) < 0 or not 0 <= rate <= 35:
        raise ValueError("Invalid frozen budget")
    return [int((i + 1) * rate) - int(i * rate) for i in range(offset, offset + cuts)]


def clip_control(name: str, replay: list[int], *, seed: int) -> list[int]:
    """Retrospective controls consume a complete realized schedule."""
    if any(type(v) is not int or not 0 <= v <= 35 for v in replay):
        raise ValueError("Invalid replay")
    values = replay.copy()
    if name == "Shuffle@clip":
        Random(seed).shuffle(values)
    elif name == "Uniform@clip" and values:
        return frozen_global_fixed(len(values), 0, Fraction(sum(values), len(values)))
    elif name not in {"Replay@arm", "Uniform@clip"}:
        raise ValueError("Unknown retrospective control")
    return values


def check_receipts(turns):
    previous = 0
    if not turns:
        raise ValueError("Missing physical final turn")
    for i, t in enumerate(turns):
        if t["actual_resubmitted_old_frames"] != previous:
            raise ValueError(f"Old-frame receipt mismatch at turn {i}")
        if t["is_final_turn"] != (i == len(turns) - 1):
            raise ValueError("Physical final turn mismatch")
        previous = t["R_frames"]
    if previous:
        raise ValueError("Physical final turn must drain")

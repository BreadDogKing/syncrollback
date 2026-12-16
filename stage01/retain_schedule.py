"""Sample-level accounting shared by causal replay and retain-aware SFT."""

from __future__ import annotations

from collections.abc import Callable, Sequence

CHUNK = 15360
FRAME = 320
LEFT = 240000
CAP = 35


def receipt(index: int, start: int, end: int, carry: int, retain: int, final: bool) -> dict:
    if (start != index * CHUNK or not 0 < end - start <= CHUNK
            or (not final and end - start != CHUNK)
            or type(carry) is not int or not 0 <= carry <= CAP or (not index and carry)):
        raise ValueError("Invalid turn or carried waveform")
    left = start - carry * FRAME
    origin = max(0, left - LEFT)
    raw_start = round((left - origin) / FRAME)
    rounded = round((end - origin) / FRAME)
    raw_end = max(raw_start + 1, rounded)
    size = raw_end - raw_start
    if (type(retain) is not int or not 0 <= retain <= min(CAP, size - 1)
            or (final and retain) or origin + raw_start * FRAME != left or size < carry):
        raise ValueError("Invalid holdback or frame origin")
    return dict(index=index, start=start, end=end, final=final, carry=carry, retain=retain,
                delta=retain - carry, cur_samples=end - left, size=size, commit=size - retain,
                commit_start=left, commit_end=end - retain * FRAME, encoder_start_sample=origin,
                raw_start_frame=raw_start, raw_end_frame=raw_end, minimum=rounded <= raw_start,
                rounding_samples=origin + raw_end * FRAME - end)


def schedule(ends: Sequence[int], choose: Callable[[int, int, int], int]) -> list[dict]:
    """Pass only current end, visible sample length and index to the selector."""
    result = []
    start = carry = 0
    for i, end in enumerate(ends):
        final = i + 1 == len(ends)
        retain = 0 if final else choose(end, end - start + carry * FRAME, i)
        row = receipt(i, start, end, carry, retain, final)
        if row["commit_start"] != (result[-1]["commit_end"] if result else 0):
            raise ValueError("Noncontiguous physical commits")
        result.append(row)
        start, carry = end, retain
    if not result or sum(t["commit"] for t in result) * FRAME != start + result[-1]["rounding_samples"]:
        raise ValueError("Frame conservation failed")
    return result


def verify_schedule(ends: Sequence[int], rows: list[dict]) -> None:
    if len(rows) != len(ends) or rows != schedule(ends, lambda end, size, i: rows[i]["retain"]):
        raise ValueError("Retain schedule drift")


def load_plans(path, manifest: list[dict]) -> dict[str, dict]:
    import json
    from collections import Counter
    plans = {}
    with path.open() as stream:
        for line, row in zip(stream, manifest, strict=True):
            plan = json.loads(line)
            uid = row["id"]
            if uid != plan["id"] or uid in plans:
                raise ValueError("Wrong schedule order or duplicate")
            verify_schedule([t["end_sample"] for t in row["turns"]], plan["turns"])
            if plan["samples"] != plan["turns"][-1]["end"]:
                raise ValueError("Sample count drift")
            if plan["policy"] in ("zero", "fixed"):
                quota = plan["fixed"]
                if quota not in (range(4, 11) if plan["policy"] == "fixed" else (0,)):
                    raise ValueError("Invalid fixed quota")
                if any(t["retain"] != quota for t in plan["turns"][:-1]):
                    raise ValueError("Nonconstant quota")
            plans[uid] = plan
    if Counter(p["policy"] for p in plans.values()) != {"zero": 2400, "fixed": 2400, "c2": 3200}:
        raise ValueError("Incorrect training mix")
    return plans

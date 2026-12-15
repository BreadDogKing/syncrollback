"""Offline association diagnostics for unpruned, no-retain prefix archives.

All frame intervals are half-open, with a single time origin at the start
of the source utterance. No reference or semantic labels enter the C2 rule.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import groupby

import numpy as np


@dataclass(frozen=True)
class Unit:
    distribution: np.ndarray
    weight: float
    peak: int


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Stable CPU FP64 reduction on small chunks."""
    def dot(x, y):
        return math.fsum(float(np.dot(x[i:i+256], y[i:i+256])) for i in range(0, len(x), 256))
    a, b = a.astype(np.float64), b.astype(np.float64)
    scale = math.sqrt(dot(a, a)*dot(b, b))
    return dot(a, b)/scale if scale else 0.


def units(audio: np.ndarray, parts: list[str], low: float, high: float) -> list[Unit]:
    """Combine split byte sequences, contiguous Latin BPE pieces and adjacent similar words."""
    if audio.ndim != 3 or len(parts) != audio.shape[1]+1:
        raise ValueError("Readback row mismatch")
    words = []
    pending = 0
    for end, text in enumerate(parts[1:], 1):
        if text.endswith("\ufffd"):
            continue
        piece = text[len(parts[pending]):]
        if any(c.isalnum() for c in piece):
            if (words and words[-1][1] == pending and piece[:1].isascii() and piece[:1].isalnum()
                    and parts[pending][-1:].isascii() and parts[pending][-1:].isalnum()):
                words[-1] = (words[-1][0], end)
            else:
                words.append((pending, end))
        pending = end
    groups = []
    previous = None
    for start, end in words:
        block = audio[:, start:end].mean(1, dtype=np.float64)
        prob = block.mean(0)
        if previous is not None and start == previous[0] and cosine(previous[1], prob) >= .85:
            groups[-1].append(block)
        else:
            groups.append([block])
        previous = end, prob
    result = []
    for blocks in groups:
        matrix = np.mean(blocks, axis=0)
        p = matrix.mean(0)
        mass = float(p.sum())
        peaks = matrix.argmax(-1)
        mad = np.median(np.abs(peaks-np.median(peaks)))
        good = mass > 1e-8 and mass >= low and mad <= high
        result.append(Unit(p / max(mass, 1e-30), float(good), int(p.argmax())))
    return result


def online_segments(vad, onset, edge):
    """Use only C2 channels. Cut before the new onset when Ch1 has receded."""
    if len(edge) != len(vad):
        raise ValueError("Frame grid mismatch")
    start = None
    spans = []
    for t, active in enumerate(vad):
        if active < .5:
            if start is not None:
                spans.append((start, t, False))
            start = None
        elif start is None:
            start = t
        elif t in onset and min(edge[t-1], edge[t]) < .5:
            spans.append((start, t, False))
            start = t
    if start is not None:
        spans.append((start, len(vad), edge[-1] >= .5))
    return spans


def mfa_segments(intervals, n):
    return [(a//320, min(n, math.ceil(b/320)), b > n*320)
            for a, b in intervals if a < n*320 and a < b]


def association(span, history, *, soft=False, gamma=1.):
    """Replay original units against the visible interval, preserving their denominators."""
    start, end, opened = span
    confidence, strong, past_mid = 0., False, False
    for batch, reencoded in history:
        terms = []
        for unit in batch:
            mass = float(unit.distribution[start:end].sum())
            evidence = min(1., mass * unit.weight)
            terms.append(1.-evidence)
            if evidence >= .35 and start <= unit.peak < end:
                strong = True
            if end-start >= 12 and float(unit.distribution[(start+end)//2:end].sum())*unit.weight >= .35:
                past_mid = True
        event = min(.85, 1.-math.prod(terms))
        overlap = any(start < b and end > a for a, b in reencoded if a < b)
        confidence = 1.-(1.-confidence*(gamma if overlap else 1.))*(1.-event)
    if opened:
        state = "OPEN_TAIL"
    elif end-start >= 12 and (confidence >= .2 or strong) and not past_mid:
        state = "UNKNOWN"
    elif soft:
        state = "COVERED" if confidence >= .6 else "UNCOVERED" if confidence < .2 else "UNKNOWN"
    else:
        state = "COVERED" if strong else "UNCOVERED"
    return state, confidence


def suffix(states, n):
    """The last covered segment is a barrier, including for empty-turn extensions."""
    start = n
    gaps = []
    blocked = False
    for a, b, state in reversed(states):
        if state == "COVERED":
            blocked = True
        elif blocked:
            gaps.append((a, b))
        else:
            start = a
    return start, gaps


def empty_extension(states, vad, onset, half, limit=35):
    """E1. Use a single continuous voiced run, with no silence bridging."""
    n = len(vad)
    start, _ = suffix(states, n)
    left = max(start, n-min(35, limit), 0)
    mask = np.zeros(n, dtype=bool)
    for a, b, state in states:
        if state != "COVERED":
            mask[max(left, a):b] = True
    mask &= np.asarray(vad) >= .5
    if not half and n >= 30 and max(vad[-30:]) < .5 and not mask.any():
        return 0, "flush"
    for active, indexes in groupby(range(left, n), key=mask.__getitem__):
        if active:
            run = list(indexes)
            peaks = [t for t in run if t in onset]
            if len(run) >= 8 and peaks:
                return n-peaks[0], "connected"
    return 0, "no_eligible_onset"


def budget(a, total, limit=35):
    a = min(a, 35, limit)
    e = min(max(0, total-a), 35-a, limit-a)
    return a, e, a+e

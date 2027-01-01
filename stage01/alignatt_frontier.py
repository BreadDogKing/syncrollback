"""固定已提交历史，比较不同注意力位置估计对非末轮留尾计划的影响。"""
from __future__ import annotations

import math
import numpy as np


def replay_frontiers(
    audio: np.ndarray,
    body: list[int],
    low: float,
    high: float,
    vad: list[float],
    onsets: list[int],
    probe: int,
) -> dict:
    """audio 为 [头, 本轮读回词片, 可见音频帧]，词首候选相对于本轮 48 帧。"""
    if audio.ndim != 3 or audio.shape[0] == 0 or audio.shape[2] < 48 or len(vad) != 48:
        raise ValueError("Expected a non-final 960 ms turn")
    if not 0 <= probe <= 35 or not (0 <= low <= 1 and high >= 0):
        raise ValueError("Invalid probe or confidence bounds")
    if sorted(set(body)) != body or any(i < 0 or i >= audio.shape[1] for i in body):
        raise ValueError("Invalid body indices")
    n = audio.shape[2]
    valid = []
    for i in body:
        row = audio[:, i, :]
        if not np.isfinite(row).all() or (row < 0).any():
            raise ValueError("Invalid attention probabilities")
        prob = row.mean(axis=0)
        mass = float(prob.sum())
        peaks = row.argmax(axis=1)
        mad = float(np.median(np.abs(peaks - np.median(peaks))))
        if mass <= 1e-8 or mass < low or mad > high:
            continue
        cumulative = prob.cumsum()
        valid.append([int(np.searchsorted(cumulative, q * mass)) + 1 for q in (.85, .70)]
                     + [int(prob.argmax()) + 1])

    def decide(front: float | None) -> dict:
        if front is None:
            return dict(front=None, attention=0, translation=0, joint=probe, reason="fallback")
        activity = sum(p >= .5 and n - 48 + k >= front for k, p in enumerate(vad))
        near = [(abs(z - front), z) for z in (n - 48 + k for k in onsets) if abs(z - front) <= 4]
        start = min(near)[1] if near else front
        translation = min(35, math.ceil(n - start)) if activity >= 4 else 0
        return dict(front=front, attention=min(35, math.ceil(n - front)),
                    translation=translation, joint=max(probe, translation),
                    reason="low_activity" if activity < 4 else "snap" if near else "direct")

    fronts = (np.quantile(valid[-3:], .8, axis=0).tolist() + [valid[-1][2]]
              if valid else [None] * 4)
    return {name: decide(f) for name, f in zip(("q85", "q70", "peak", "last"), fronts)}

"""Causal, source-timed association and coverage state for streaming translation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from itertools import groupby
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class AudioColumnMap:
    """Map a contiguous group of Raw-KV audio columns to original 50 Hz frames."""

    column_start: int
    column_end: int
    source_start_frame: int | None
    source_end_frame: int | None
    turn_index: int
    version: int

    @property
    def usable(self) -> bool:
        return (
            self.source_start_frame is not None
            and self.source_end_frame is not None
            and self.column_end - self.column_start
            == self.source_end_frame - self.source_start_frame
            and self.column_end > self.column_start
        )


@dataclass(frozen=True)
class CandidateWordSpan:
    start_frame: int
    end_frame: int
    open_tail: bool = False
    label: str | None = None

    def __post_init__(self) -> None:
        if self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise ValueError("Candidate word spans must be non-empty source-frame intervals")


@dataclass(frozen=True)
class AssociationContribution:
    turn_index: int
    source_interval: tuple[int, int]
    accepted_token_ids: tuple[int, ...]
    mass_fraction: float
    reliability: float
    reencoded_overlap: bool
    readback_version: int


@dataclass
class CommittedAssociation:
    association_confidence: float = 0.0
    contributions: list[AssociationContribution] = field(default_factory=list)
    commit_status: list[dict[str, Any]] = field(default_factory=list)
    semantic_status: str = "UNKNOWN"


@dataclass
class CoverageCell:
    start_frame: int
    end_frame: int
    state: str = "UNKNOWN"
    confidence: float = 0.0
    open_tail: bool = False
    past_mid: bool = False
    association: CommittedAssociation = field(default_factory=CommittedAssociation)


@dataclass
class DraftEvidence:
    turn_index: int
    token_ids: tuple[int, ...]
    accepted_prefix_length: int
    observer_abstain: bool
    mapped_columns: int
    row_audio_mass: tuple[float, ...]
    row_peak_source_frame: tuple[int | None, ...]
    row_peak_mad: tuple[float | None, ...]
    readback_version: int


LEGACY_K8 = ((5, 4), (15, 11), (12, 24), (11, 10), (12, 25), (19, 27), (13, 10), (5, 13))
DEFAULT_READBACK_HEADS = LEGACY_K8[:6]
# Pre-existing Legacy frontier calibration, independent of the candidate talks.
LEGACY_LOW = 0.44550129771232605
LEGACY_HIGH = 4.700000000000003


@dataclass(frozen=True)
class Unit:
    distribution: np.ndarray
    weight: float
    peak: int
    indices: tuple[int, ...] = ()
    audio_mass: float = 0.
    mad: float = 0.


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Stable CPU FP64 reduction on small chunks."""
    def dot(x, y):
        return math.fsum(float(np.dot(x[i:i+256], y[i:i+256])) for i in range(0, len(x), 256))
    a, b = a.astype(np.float64), b.astype(np.float64)
    scale = math.sqrt(dot(a, a)*dot(b, b))
    return dot(a, b)/scale if scale else 0.


def units(audio: np.ndarray, parts: list[str], low: float, high: float, *, merge_cosine=.85) -> list[Unit]:
    """Combine split byte sequences, contiguous Latin BPE pieces and adjacent similar words."""
    if audio.ndim != 3 or len(parts) != audio.shape[1]+1:
        raise ValueError("Readback row mismatch")
    if not np.isfinite(audio).all() or (audio < 0).any():
        raise ValueError("Invalid audio probabilities")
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
    indices = []
    previous = None
    for start, end in words:
        block = audio[:, start:end].mean(1, dtype=np.float64)
        prob = block.mean(0)
        if previous is not None and start == previous[0] and cosine(previous[1], prob) >= merge_cosine:
            groups[-1].append(block)
            indices[-1].extend(range(start, end))
        else:
            groups.append([block])
            indices.append(list(range(start, end)))
        previous = end, prob
    result = []
    for blocks, idx in zip(groups, indices, strict=True):
        matrix = np.mean(blocks, axis=0)
        p = matrix.mean(0)
        mass = float(p.sum())
        peaks = matrix.argmax(-1)
        mad = np.median(np.abs(peaks-np.median(peaks)))
        good = mass > 1e-8 and mass >= low and mad <= high
        result.append(Unit(p / max(mass, 1e-30), float(good), int(p.argmax()), tuple(idx), mass, float(mad)))
    return result


def online_segments(vad, onset, edge, *, split_peak=None):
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
        spans.append((start, len(vad), bool(edge[-1] >= .5)))
    # Only an extracted local maximum can subdivide the last voiced open run.
    # The left piece still has to pass its own association and midpoint tests.
    if spans and spans[-1][2] and split_peak is not None and split_peak in onset:
        a, b, _ = spans[-1]
        if a < split_peak < b:
            spans[-1:] = [(a, split_peak, False), (split_peak, b, True)]
    return spans


def evaluate_span(span, history, *, soft=False, gamma=1., e_max=.85, theta_low=.2,
                  theta_high=.6, midpoint="peak"):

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
            if end-start >= 12:
                if midpoint == "mass_r2":
                    past_mid |= float(unit.distribution[(start+end)//2:end].sum())*unit.weight >= .35
                elif evidence >= .35 and (start+end)/2 <= unit.peak < end:
                    past_mid = True
        event = min(e_max, 1.-math.prod(terms))
        overlap = any(start < b and end > a for a, b in reencoded if a < b)
        confidence = 1.-(1.-confidence*(gamma if overlap else 1.))*(1.-event)
    if opened:
        state = "OPEN_TAIL"
    elif end-start >= 12 and (confidence >= theta_low or strong) and not past_mid:
        state = "UNKNOWN"
    elif soft:
        state = "COVERED" if confidence >= theta_high else "UNCOVERED" if confidence < theta_low else "UNKNOWN"
    else:
        state = "COVERED" if strong else "UNCOVERED"
    return state, confidence, past_mid


def association(span, history, **kwargs):
    return evaluate_span(span, history, **kwargs)[:2]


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
    return start, gaps[::-1]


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


@dataclass
class CoverageState:
    """Persistent causal ledger. Text commits are append-only and semantics stay UNKNOWN."""

    cells: dict[int, CoverageCell] = field(default_factory=dict)
    committed_text: list[dict[str, Any]] = field(default_factory=list)
    semantic_status: str = "UNKNOWN"
    last_draft_evidence: DraftEvidence | None = None
    e_max: float = 0.85
    gamma: float = 0.7
    theta_low: float = 0.2
    theta_high: float = 0.6
    merge_cosine: float = 0.85
    readback_version: int = 0

    low: float = LEGACY_LOW
    high: float = LEGACY_HIGH
    history: list = field(default_factory=list, repr=False)
    activity: list = field(default_factory=list, repr=False)
    unfinished: list = field(default_factory=list, repr=False)
    onsets: set = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        if not (0 <= self.low <= 1 and self.high >= 0 and 0 <= self.e_max <= 1 and 0 <= self.gamma <= 1
                and 0 <= self.theta_low < self.theta_high <= 1
                and 0 <= self.merge_cosine <= 1):
            raise ValueError("Invalid coverage thresholds")

    @staticmethod
    def _mapped_audio(readback, per_head, maps, n):
        if readback is None or readback.ndim != 2 or readback.shape[0] != n:
            return None, 0
        raw = per_head if per_head is not None else readback[None, :, :]
        if raw.ndim != 3 or raw.shape[1:] != readback.shape or not raw.shape[0]:
            raise ValueError("Per-head readback shape mismatch")
        valid = [m for m in maps if m.usable]
        if not valid:
            return None, 0
        end = max(m.source_end_frame for m in valid)
        audio = np.zeros((*raw.shape[:2], end), dtype=raw.dtype)
        prev_col = prev_frame = count = 0
        for m in valid:
            if (m.column_start < prev_col or m.source_start_frame < prev_frame
                    or m.column_end > raw.shape[-1]):
                raise ValueError("Invalid or overlapping Raw-KV audio mapping")
            audio[:, :, m.source_start_frame:m.source_end_frame] = raw[:, :, m.column_start:m.column_end]
            prev_col, prev_frame = m.column_end, m.source_end_frame
            count += m.column_end-m.column_start
        return audio, count

    def _merge_candidates(self, candidates, changes):
        # The new segmentation owns the re-encoded interval. A slight shift at
        # the same word keeps its original source extent. Never clone a cell
        # across two new segments or merge two new onset-separated words.
        fresh = sorted(candidates, key=lambda x: x.start_frame)
        if any(x.end_frame > y.start_frame for x, y in zip(fresh, fresh[1:])):
            raise ValueError("Overlapping acoustic candidates")
        spans = [[s.start_frame, s.end_frame, s.open_tail] for s in fresh]
        retained = []
        for cell in self.cells.values():
            a, b = cell.start_frame, cell.end_frame
            hits = [i for i, s in enumerate(fresh) if a < s.end_frame and s.start_frame < b]
            if not hits and cell.open_tail and fresh and b == fresh[0].start_frame:
                hits = [0]
            if hits:
                first, last = hits[0], hits[-1]
                spans[first][0] = min(a, spans[first][0])
                spans[last][1] = max(b, spans[last][1])
            elif any(x <= a and b <= y for x, y in changes):
                # No new speech detected. Keep history for a later Readback,
                # but a vanished open boundary cannot stay open forever.
                retained.append((a, b, False))
            else:
                retained.append((a, b, cell.open_tail and not fresh))
        return sorted(retained + [tuple(s) for s in spans])

    def update_from_readback(
        self, *, turn_index: int, draft_token_ids: Sequence[int],
        accepted_token_ids: Sequence[int], token_texts: Sequence[str],
        readback: np.ndarray | None, per_head_readback: np.ndarray | None,
        column_maps: Sequence[AudioColumnMap], candidates: Sequence[CandidateWordSpan],
        reencoded_intervals: Sequence[tuple[int, int]], observer_abstain: bool = False,
        decoded_parts: Sequence[str] | None = None,
        global_segments: bool = False,
    ) -> dict[str, Any]:
        draft, accepted = tuple(map(int, draft_token_ids)), tuple(map(int, accepted_token_ids))
        if accepted != draft[:len(accepted)] or len(token_texts) != len(draft):
            raise ValueError("Expected an accepted prefix and aligned draft pieces")
        audio, count = self._mapped_audio(readback, per_head_readback, column_maps, len(draft))
        abstain = observer_abstain or audio is None
        mass, peaks, mad = [], [], []
        for i in range(len(draft)):
            if audio is None:
                mass.append(0.)
                peaks.append(None)
                mad.append(None)
                continue
            p = audio[:, i].mean(0, dtype=np.float64)
            h = audio[:, i].argmax(-1)
            mass.append(float(p.sum()))
            peaks.append(int(p.argmax()) if mass[-1] else None)
            mad.append(float(np.median(np.abs(h-np.median(h)))))
        parts = list(decoded_parts) if decoded_parts is not None else [""]
        if decoded_parts is None:
            for piece in token_texts:
                parts.append(parts[-1]+piece)
        if len(parts) != len(draft)+1:
            raise ValueError("Missing cumulative token decoding")
        n = len(accepted)
        batch = (units(audio[:, :n], parts[:n+1], self.low, self.high, merge_cosine=self.merge_cosine)
                 if n and not abstain else [])
        before = {str(k): c.confidence for k, c in self.cells.items()}
        spans = ([(c.start_frame, c.end_frame, c.open_tail) for c in candidates]
                 if global_segments else self._merge_candidates(candidates, reencoded_intervals))
        self.readback_version += 1
        self.last_draft_evidence = DraftEvidence(
            turn_index, draft, n, abstain, count, tuple(mass), tuple(peaks), tuple(mad),
            self.readback_version)
        self.committed_text.extend(dict(token_id=t, turn_index=turn_index, text=token_texts[i])
                                   for i, t in enumerate(accepted))
        self.history.append((batch, tuple(reencoded_intervals), accepted, turn_index, self.readback_version))
        # Reproject past accepted units onto the current word boundaries. Their
        # original denominators never see future audio. Each gamma is applied once.
        history = [(b, r) for b, r, *_ in self.history]
        self.cells = {}
        for a, b, opened in spans:
            state, conf, right = evaluate_span(
                (a, b, opened), history, soft=True, gamma=self.gamma, e_max=self.e_max,
                theta_low=self.theta_low, theta_high=self.theta_high)
            cell = CoverageCell(a, b, state, conf, opened, right)
            ledger = cell.association
            ledger.association_confidence = conf
            for group, changed, tokens, turn, version in self.history:
                overlap = any(a < y and b > x for x, y in changed if x < y)
                for u in group:
                    share = float(u.distribution[a:b].sum())
                    if share*u.weight <= 0:
                        continue
                    ids = tuple(tokens[i] for i in u.indices)
                    ledger.contributions.append(AssociationContribution(
                        turn, (a, b), ids, share, u.weight, overlap, version))
                    ledger.commit_status.extend(dict(token_id=t, turn_index=turn) for t in ids)
            if not opened and abstain and not ledger.contributions:
                cell.state = "UNKNOWN"
            self.cells[a] = cell
        return dict(before=before, after={str(k):c.confidence for k,c in self.cells.items()},
                    states=self.snapshot(), interior_gap=self.interior_gaps(), observer_abstain=abstain,
                    updated_cells=sorted(self.cells), committed_token_count=n,
                    draft_evidence=asdict(self.last_draft_evidence), semantic_status="UNKNOWN")

    def intervals(self):
        return [(c.start_frame, c.end_frame, c.state) for c in
                sorted(self.cells.values(), key=lambda x: x.start_frame)]

    def suggested_tail(self, current_end_frame: int, *, max_frames: int = 35,
                       flush_silence_frames: int = 30) -> tuple[int, list[tuple[int, int]]]:
        if current_end_frame <= 0 or max_frames < 0:
            raise ValueError("Invalid tail horizon")
        states = self.intervals()
        start, gaps = suffix(states, current_end_frame)
        if states and current_end_frame-states[-1][1] >= flush_silence_frames:
            return 0, gaps
        return min(max_frames, current_end_frame-start), gaps

    def interior_gaps(self):
        return suffix(self.intervals(), 0)[1]

    def snapshot(self) -> list[dict[str, Any]]:
        return [dict(
            start_frame=c.start_frame, end_frame=c.end_frame, state=c.state,
            confidence=c.confidence, open_tail=c.open_tail, past_mid=c.past_mid,
            association_confidence=c.association.association_confidence,
            contributions=[asdict(item) for item in c.association.contributions],
            commit_status=list(c.association.commit_status), semantic_status="UNKNOWN",
        ) for c in sorted(self.cells.values(), key=lambda x: x.start_frame)]

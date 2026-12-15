"""Causal, source-timed association and coverage state for streaming translation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
import unicodedata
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

    def __post_init__(self) -> None:
        if not (0 <= self.e_max <= 1 and 0 <= self.gamma <= 1
                and 0 <= self.theta_low < self.theta_high <= 1
                and 0 <= self.merge_cosine <= 1):
            raise ValueError("Invalid coverage thresholds")

    @staticmethod
    def _is_punctuation(value: str) -> bool:
        value = value.lstrip("Ġ▁").strip()
        return bool(value) and all(unicodedata.category(c).startswith("P") for c in value)

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-15 else 0.0

    def _units(self, rows: np.ndarray, tokens: Sequence[str]) -> list[tuple[np.ndarray, tuple[int, ...]]]:
        """Join BPE continuations, then merge adjacent rows with similar audio distributions."""
        if rows.ndim != 2 or rows.shape[0] != len(tokens):
            raise ValueError("Readback rows and accepted tokens disagree")
        bpe: list[tuple[np.ndarray, tuple[int, ...]]] = []
        for i, (row, token) in enumerate(zip(rows, tokens, strict=True)):
            if not np.isfinite(row).all() or (row < 0).any():
                raise ValueError("Readback contains invalid probabilities")
            if self._is_punctuation(token):
                continue
            begins_word = bool(re.match(r"^(?:Ġ|▁|\s)", token))
            has_cjk = any(
                "CJK" in unicodedata.name(c, "")
                for c in token if not c.isspace()
            )
            continues_bytes = "�" in token or not token
            if bpe and (continues_bytes or (not begins_word and not has_cjk)):
                previous, indices = bpe[-1]
                bpe[-1] = ((previous * len(indices) + row) / (len(indices) + 1), indices + (i,))
            else:
                bpe.append((row.astype(np.float64), (i,)))
        merged: list[tuple[np.ndarray, tuple[int, ...]]] = []
        for row, indices in bpe:
            if merged and self._cosine(merged[-1][0], row) >= self.merge_cosine:
                previous, old_indices = merged[-1]
                merged[-1] = ((previous + row) / 2.0, old_indices + indices)
            else:
                merged.append((row, indices))
        return merged

    @staticmethod
    def _column_frame_map(maps: Sequence[AudioColumnMap], columns: int) -> list[int | None]:
        result: list[int | None] = [None] * columns
        for span in maps:
            if not span.usable:
                continue
            for offset in range(span.column_end - span.column_start):
                result[span.column_start + offset] = span.source_start_frame + offset
        return result

    def update_from_readback(
        self,
        *,
        turn_index: int,
        draft_token_ids: Sequence[int],
        accepted_token_ids: Sequence[int],
        token_texts: Sequence[str],
        readback: np.ndarray | None,
        per_head_readback: np.ndarray | None,
        column_maps: Sequence[AudioColumnMap],
        candidates: Sequence[CandidateWordSpan],
        reencoded_intervals: Sequence[tuple[int, int]],
        observer_abstain: bool = False,
        reliability_floor: float = 0.35,
    ) -> dict[str, Any]:
        """Update associations from accepted rows only, then return auditable state deltas."""
        draft = tuple(map(int, draft_token_ids))
        accepted = tuple(map(int, accepted_token_ids))
        if len(accepted) > len(draft) or accepted != draft[:len(accepted)]:
            raise ValueError("Committed text must be an accepted draft prefix")
        if len(token_texts) != len(draft):
            raise ValueError("Decoded draft pieces do not match draft token IDs")
        self.semantic_status = "UNKNOWN"
        self.readback_version += 1
        mapped = (readback is not None and readback.ndim == 2
                  and readback.shape[0] == len(draft)
                  and len(self._column_frame_map(column_maps, readback.shape[1])) == readback.shape[1]
                  and any(span.usable for span in column_maps))
        abstain = bool(observer_abstain or not mapped)
        source_frames = self._column_frame_map(column_maps, readback.shape[1]) if mapped else []
        valid_columns = np.asarray([i for i, frame in enumerate(source_frames) if frame is not None], dtype=np.int64)
        row_mass: list[float] = []
        row_peaks: list[int | None] = []
        row_mad: list[float | None] = []
        for row_idx in range(len(draft)):
            if not mapped or not len(valid_columns):
                row_mass.append(0.0)
                row_peaks.append(None)
                row_mad.append(None)
                continue
            row_mass.append(float(readback[row_idx, valid_columns].sum()))
            local_peak = int(valid_columns[int(np.argmax(readback[row_idx, valid_columns]))])
            row_peaks.append(source_frames[local_peak])
            if per_head_readback is None:
                row_mad.append(None)
            else:
                peaks = []
                for head_row in per_head_readback[:, row_idx, valid_columns]:
                    peaks.append(source_frames[int(valid_columns[int(np.argmax(head_row))])])
                median = float(np.median(peaks))
                row_mad.append(float(np.median(np.abs(np.asarray(peaks)-median))))
        self.last_draft_evidence = DraftEvidence(
            turn_index=int(turn_index), token_ids=draft, accepted_prefix_length=len(accepted),
            observer_abstain=abstain,
            mapped_columns=int(len(valid_columns)),
            row_audio_mass=tuple(row_mass), row_peak_source_frame=tuple(row_peaks),
            row_peak_mad=tuple(row_mad), readback_version=self.readback_version,
        )
        for token_id in accepted:
            self.committed_text.append(dict(token_id=token_id, turn_index=int(turn_index)))
        before = {str(k): cell.confidence for k, cell in self.cells.items()}

        token_texts_accepted = token_texts[:len(accepted)]
        row_units = self._units(readback[:len(accepted)], token_texts_accepted) if mapped and accepted else []
        if per_head_readback is not None and mapped and (
            per_head_readback.ndim != 3 or per_head_readback.shape[1:] != readback.shape
        ):
            raise ValueError("Per-head readback shape mismatch")

        valid_columns = np.asarray([i for i, frame in enumerate(source_frames) if frame is not None], dtype=np.int64)
        units_with_reliability = []
        for unit_row, token_rows in row_units:
            total_audio = float(unit_row[valid_columns].sum()) if len(valid_columns) else 0.0
            reliability = 0.0
            if total_audio > 1e-12 and not abstain:
                if per_head_readback is None:
                    reliability = min(1.0, total_audio/max(reliability_floor, 1e-12))
                else:
                    head = per_head_readback[:, token_rows, :].mean(axis=1)
                    head_masses = head[:, valid_columns].sum(axis=1)
                    peaks = np.argmax(head[:, valid_columns], axis=1)
                    peak_frames = np.asarray([source_frames[int(valid_columns[k])] for k in peaks])
                    mad = float(np.median(np.abs(peak_frames-np.median(peak_frames))))
                    reliability = min(1.0, float(head_masses.mean())/max(reliability_floor, 1e-12))
                    reliability *= math.exp(-mad/4.0)
            units_with_reliability.append((unit_row, token_rows, total_audio, reliability))
        contributions: dict[int, list[AssociationContribution]] = {}
        for candidate in candidates:
            cell = self._find_cell(candidate)
            cell.start_frame = min(cell.start_frame, candidate.start_frame)
            cell.end_frame = max(cell.end_frame, candidate.end_frame)
            cell.open_tail = candidate.open_tail
            cell.association.semantic_status = "UNKNOWN"
            terms: list[float] = []
            current_contributions: list[AssociationContribution] = []
            for unit_row, token_rows, total_audio, reliability in units_with_reliability:
                in_span = [i for i in valid_columns
                           if candidate.start_frame <= source_frames[int(i)] < candidate.end_frame]
                mass = float(unit_row[in_span].sum()) / total_audio if total_audio > 1e-12 else 0.0
                contribution = min(1.0, max(0.0, mass * reliability))
                terms.append(1.0 - contribution)
                if contribution > 0:
                    intersect = any(candidate.start_frame < b and candidate.end_frame > a
                                    for a, b in reencoded_intervals)
                    current_contributions.append(AssociationContribution(
                        turn_index=int(turn_index),
                        source_interval=(candidate.start_frame, candidate.end_frame),
                        accepted_token_ids=tuple(accepted[i] for i in token_rows if i < len(accepted)),
                        mass_fraction=mass, reliability=reliability,
                        reencoded_overlap=intersect, readback_version=self.readback_version,
                    ))
            event = min(self.e_max, 1.0 - math.prod(terms)) if terms else 0.0
            decay = self.gamma if any(candidate.start_frame < b and candidate.end_frame > a
                                      for a, b in reencoded_intervals) else 1.0
            cell.confidence = 1.0 - (1.0 - cell.confidence * decay) * (1.0 - event)
            cell.association.association_confidence = cell.confidence
            cell.association.contributions.extend(current_contributions)
            cell.association.commit_status.extend(
                dict(token_id=token_id, turn_index=int(turn_index)) for token_id in accepted
            )
            contributions[candidate.start_frame] = current_contributions
            long_tail_covered = False
            if candidate.end_frame-candidate.start_frame >= 12 and mapped:
                right_start = (candidate.start_frame+candidate.end_frame)//2
                for unit_row, _, total_audio, reliability in units_with_reliability:
                    if total_audio <= 1e-12:
                        continue
                    right_mass = sum(float(unit_row[i]) for i in valid_columns
                                     if right_start <= source_frames[int(i)] < candidate.end_frame) / total_audio
                    if right_mass*reliability >= reliability_floor:
                        long_tail_covered = True
                        break
            if candidate.open_tail:
                cell.state = "OPEN_TAIL"
            elif abstain and not cell.association.contributions:
                cell.state = "UNKNOWN"
            elif candidate.end_frame-candidate.start_frame >= 12 and event > 0 and not long_tail_covered:
                cell.state = "UNKNOWN"
            elif cell.confidence >= self.theta_high:
                cell.state = "COVERED"
            elif cell.confidence < self.theta_low:
                cell.state = "UNCOVERED"
            else:
                cell.state = "UNKNOWN"
        return dict(
            before=before,
            after={str(k):cell.confidence for k,cell in self.cells.items()},
            states=self.snapshot(),
            interior_gap=self.interior_gaps(),
            observer_abstain=abstain,
            updated_cells=sorted(contributions),
            committed_token_count=len(accepted),
            draft_evidence=asdict(self.last_draft_evidence),
            semantic_status="UNKNOWN",
        )

    def _find_cell(self, candidate: CandidateWordSpan) -> CoverageCell:
        exact = self.cells.get(candidate.start_frame)
        if exact is not None:
            return exact
        for cell in list(self.cells.values()):
            if (cell.open_tail and candidate.start_frame <= cell.end_frame
                    and candidate.end_frame >= cell.start_frame):
                self.cells.pop(cell.start_frame, None)
                cell.start_frame = min(cell.start_frame, candidate.start_frame)
                cell.end_frame = max(cell.end_frame, candidate.end_frame)
                self.cells[cell.start_frame] = cell
                return cell
        cell = CoverageCell(candidate.start_frame, candidate.end_frame,
                            state="OPEN_TAIL" if candidate.open_tail else "UNKNOWN",
                            open_tail=candidate.open_tail)
        self.cells[candidate.start_frame] = cell
        return cell

    def suggested_tail(self, current_end_frame: int, *, max_frames: int = 35) -> tuple[int, list[tuple[int, int]]]:
        """Return only the contiguous uncertain suffix and separately list interior gaps."""
        if current_end_frame <= 0 or max_frames < 0:
            raise ValueError("Invalid tail horizon")
        cursor = current_end_frame
        included = []
        while cursor > max(0, current_end_frame-max_frames):
            candidates = [cell for cell in self.cells.values()
                          if cell.start_frame < cursor and cell.end_frame >= cursor]
            if not candidates:
                break
            cell = max(candidates, key=lambda x: (x.start_frame, x.end_frame))
            if cell.state == "COVERED":
                break
            included.append((max(cell.start_frame, current_end_frame-max_frames), cursor))
            cursor = cell.start_frame
        return min(max_frames, current_end_frame-cursor), self.interior_gaps()

    def interior_gaps(self) -> list[tuple[int, int]]:
        ordered = sorted(self.cells.values(), key=lambda cell: cell.start_frame, reverse=True)
        barrier = False
        gaps = []
        for cell in ordered:
            if cell.state == "COVERED":
                barrier = True
            elif barrier:
                gaps.append((cell.start_frame, cell.end_frame))
        gaps.reverse()
        return gaps

    def snapshot(self) -> list[dict[str, Any]]:
        return [dict(
            start_frame=cell.start_frame, end_frame=cell.end_frame,
            state=cell.state, confidence=cell.confidence, open_tail=cell.open_tail,
            association_confidence=cell.association.association_confidence,
            contributions=[asdict(item) for item in cell.association.contributions],
            commit_status=list(cell.association.commit_status),
            semantic_status="UNKNOWN",
        ) for cell in sorted(self.cells.values(), key=lambda value:value.start_frame)]

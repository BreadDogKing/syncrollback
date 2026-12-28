"""Acoustic Boundary Candidate & Cut-Completeness Probe (v4 Pre-Freeze Final).

Fixes Reviewer Counterexample #2 (`[0..400ms], [400..800ms]` cut at `440ms`):
    Previously, merging word-onset and word-completion peaks into a single channel caused the
    onset peak of Word 2 (`400ms`, frame 20) to sit within 2 frames of the `440ms` cut (frame 22),
    falsely triggering `ended_at_word_boundary = True` when Word 2 had just started (`40ms`)!

    Now the ~0.65M probe outputs 3 distinct channels sharing the exact same lightweight trunk:
      - Channel 0 (`onset_boundary_prob`): Gaussian-smoothed (`±30ms`) candidate word-onset / boundary
        peaks `{s_m, conf_m}` -> answers ONLY *"where can re-listening cleanly start?"*
      - Channel 1 (`in_unfinished_word_prob`): Dedicated supervision (`1.0` strictly inside
        `[start_f, true_end_f - 1)`, `0.0` at completion & silence) -> answers ONLY *"did the current
        chunk cut slice through an unfinished word?"* (At `440ms` = frame 21, `in_unfinished_word = 1.0`,
        immediately flagging the cut as incomplete while Channel 0 snaps the rewind start to `400ms` = frame 20!)
      - Channel 2 (`speech_active_prob`): `1.0` on `[start_f, true_end_f)`, `0.0` on silence -> enables
        independent `[relisten_start, relisten_end)` spans so >700ms trailing pauses never waste the
        re-listening budget on dead silence!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class CandidateBoundary:
    """A candidate word-onset / boundary frame index (`20ms` grid) and its probe confidence."""

    frame_idx: int
    confidence: float


@dataclass(frozen=True)
class TailBoundaryCandidates:
    """Recent candidate re-listening start points and dedicated cut-completeness diagnosis."""

    candidates: list[CandidateBoundary]  # Sorted ascending by `frame_idx`
    last_active_speech_frame: int        # Exclusive index `S_speech <= S` (excludes trailing silence)
    cut_in_unfinished_word: bool         # Dedicated check at `S - 1` (immune to nearby word-onset peaks!)
    ended_at_word_boundary: bool         # `not cut_in_unfinished_word`
    unfinished_tail_frames: int          # Estimated broken-subword span from onset to `S` (`0` if clean)
    unfinished_start_frame: int | None = None  # Earliest frame in the contiguous Ch1 unfinished suffix


class WordCompletenessProbe(nn.Module):
    """Lightweight ~0.65M 3-channel probe over frozen Whisper encoder states `(B, S, 1280)`.

    Channels (`dim=-1` of size 3):
        - `[..., 0]`: soft candidate word-onset/boundary heatmap logit (`boundary_heatmap`)
        - `[..., 1]`: dedicated mid-word cut indicator logit (`in_unfinished_word`)
        - `[..., 2]`: active speech indicator logit (`speech_active`)
    """

    def __init__(
        self,
        encoder_dim: int = 1280,
        hidden_dim: int = 256,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}.")
        self.in_proj = nn.Linear(encoder_dim, hidden_dim)
        self.temporal_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=1,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, encoder_states: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        """Return `(B, S, 3)` logits: `[boundary_heatmap, in_unfinished_word, speech_active]`."""
        x = F.gelu(self.in_proj(encoder_states))
        if valid_mask is not None:
            mask = valid_mask.to(device=x.device, dtype=x.dtype)
            if mask.shape != x.shape[:2]:
                raise ValueError("valid_mask must have shape (batch, frames)")
            # The biased projection maps padded zero features to nonzero activations.
            x = x * mask.unsqueeze(-1)
        conv_out = self.temporal_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm1(x + F.gelu(conv_out))
        return self.ffn(x)

    @torch.no_grad()
    def predict_probs(
        self, encoder_states: Tensor, valid_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(boundary_probs, in_unfinished_word_probs, speech_active_probs)`, each `(B, S)`."""
        logits = self.forward(
            encoder_states.to(dtype=self.in_proj.weight.dtype), valid_mask=valid_mask
        ).float()
        probs = torch.sigmoid(logits)
        return probs[..., 0], probs[..., 1], probs[..., 2]

    def compute_loss(
        self,
        encoder_states: Tensor,
        boundary_targets: Tensor,
        in_unfinished_targets: Tensor,
        speech_active_targets: Tensor,
        valid_mask: Tensor | None = None,
        boundary_pos_weight: float = 3.0,
        *,
        cut_weights: Tensor | None = None,
    ) -> Tensor:
        """Joint BCE loss across all 3 channels."""
        logits = self.forward(encoder_states, valid_mask=valid_mask).float()
        b_tgt = boundary_targets.float().to(logits.device)
        u_tgt = in_unfinished_targets.float().to(logits.device)
        a_tgt = speech_active_targets.float().to(logits.device)

        pw = torch.tensor(boundary_pos_weight, dtype=torch.float32, device=logits.device)
        loss_b = F.binary_cross_entropy_with_logits(
            logits[..., 0], b_tgt, pos_weight=pw, reduction="none"
        )
        loss_u = F.binary_cross_entropy_with_logits(
            logits[..., 1], u_tgt, reduction="none"
        )
        loss_a = F.binary_cross_entropy_with_logits(
            logits[..., 2], a_tgt, reduction="none"
        )
        loss_mat = 0.4 * loss_b + 0.4 * loss_u + 0.2 * loss_a

        if valid_mask is not None:
            mask = valid_mask.float().to(logits.device)
            frame_loss = (loss_mat * mask).sum() / mask.sum().clamp_min(1.0)
            if cut_weights is None:
                return frame_loss
            lengths = mask.sum(-1).long()
            if (lengths <= 0).any() or cut_weights.shape != lengths.shape:
                raise ValueError("Expected positive lengths and one cut weight per example")
            # The data loader checks the physical word-cut class against u_tgt.
            last_loss = loss_u.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)
            return frame_loss + 0.1 * (last_loss * cut_weights.to(last_loss)).mean()
        if cut_weights is not None:
            raise ValueError("Cut loss requires valid_mask")
        return loss_mat.mean()


def build_probe_supervision_labels(
    word_spans_sec: Sequence[tuple[float, float]],
    num_frames: int,
    *,
    frame_ms: float = 20.0,
    tolerance_sigma_frames: float = 1.5,
    boundary_release_frames: int = 1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct `(onset_boundary_heatmap, in_unfinished_word, speech_active)` targets of shape `(num_frames,)`.

    1. `onset_boundary_heatmap`: Gaussian peaks (`sigma = 1.5` frames = `±30ms`) centered ONLY at
       each word's start frame `start_f` (candidate re-listening start points!).
    2. `in_unfinished_word`: `1.0` strictly inside `[start_f, true_end_f - boundary_release_frames)`,
       `0.0` at completion `true_end_f - 1` and silence. Note that if Word 2 (`400..800ms`) is cut
       at `440ms` (`num_frames = 22`), frames `20, 21` are BOTH `1.0` (`cut_in_unfinished_word = True`),
       while `onset_boundary_heatmap` peaks right at frame `20` (`400ms`), pinpointing the exact rewind start!
    3. `speech_active`: `1.0` on `[start_f, min(num_frames, true_end_f))`, `0.0` on silence.
    """
    if num_frames <= 0:
        empty = torch.empty(0, dtype=torch.float32)
        return empty, empty.clone(), empty.clone()

    frame_idx = torch.arange(num_frames, dtype=torch.float32)
    onset_heatmap = torch.zeros(num_frames, dtype=torch.float32)
    in_unfinished = torch.zeros(num_frames, dtype=torch.float32)
    speech_active = torch.zeros(num_frames, dtype=torch.float32)
    frame_sec = frame_ms / 1000.0
    denom = 2.0 * max(1e-4, float(tolerance_sigma_frames)) ** 2

    onset_centers: list[float] = []
    for start_sec, end_sec in word_spans_sec:
        if end_sec <= start_sec:
            continue
        start_f_float = start_sec / frame_sec
        end_f_float = end_sec / frame_sec

        s_i = max(0, int(math.floor(start_f_float + 1e-9)))
        true_e_i = int(math.ceil(end_f_float - 1e-9))

        active_end = min(num_frames, true_e_i)
        if active_end > s_i:
            speech_active[s_i:active_end] = 1.0

        unfin_end = min(num_frames, true_e_i - max(1, boundary_release_frames))
        if unfin_end > s_i:
            in_unfinished[s_i:unfin_end] = 1.0

        if 0.0 <= start_f_float < float(num_frames):
            onset_centers.append(start_f_float)

    for center in onset_centers:
        kernel = torch.exp(-((frame_idx - float(center)) ** 2) / denom)
        onset_heatmap = torch.maximum(onset_heatmap, kernel)

    return onset_heatmap, in_unfinished, speech_active


def extract_tail_boundary_candidates(
    onset_boundary_probs: Tensor,
    in_unfinished_word_probs: Tensor,
    speech_active_probs: Tensor | None = None,
    *,
    min_peak_confidence: float = 0.35,
    unfinished_cut_threshold: float = 0.5,
    unfinished_start_threshold: float | None = 0.5,
    speech_active_threshold: float = 0.5,
    lookback_window_frames: int = 45,
    conv_margin_frames: int = 1,
    max_subword_holdback_frames: int = 24,
) -> TailBoundaryCandidates:
    """Extract onset candidates and detect a mid-word cut.

    When Ch1 marks a contiguous unfinished suffix, its left edge can move the
    relisten start earlier than a late Ch0 onset candidate. Passing
    ``unfinished_start_threshold=None`` disables that correction for onset-only
    diagnostic policies. A missing Ch0 candidate keeps the historical fallback.
    """
    b_probs = onset_boundary_probs.detach().reshape(-1).float()
    u_probs = in_unfinished_word_probs.detach().reshape(-1).float()
    total_frames = int(b_probs.numel())
    if total_frames == 0:
        return TailBoundaryCandidates([], 0, False, True, 0, 0)
    if u_probs.numel() != total_frames:
        raise ValueError("onset_boundary_probs and in_unfinished_word_probs must have identical length.")

    if speech_active_probs is not None:
        act = speech_active_probs.detach().reshape(-1).float()
        active_idx = (act >= speech_active_threshold).nonzero(as_tuple=True)[0]
        last_active = int(active_idx[-1].item()) + 1 if active_idx.numel() > 0 else 0
    else:
        last_active = total_frames

    # Anchor lookback window to `last_active` (NOT `total_frames`) so long trailing pauses (>700ms)
    # never push the active speech word-onset peaks outside the candidate search window!
    anchor_end = last_active if last_active > 0 else total_frames
    scan_start = max(0, anchor_end - int(lookback_window_frames))
    candidates: list[CandidateBoundary] = []
    for idx in range(scan_start, total_frames):
        val = float(b_probs[idx].item())
        if val < min_peak_confidence:
            continue
        left_ok = True if idx == 0 else (val >= float(b_probs[idx - 1].item()))
        right_ok = True if idx == total_frames - 1 else (val >= float(b_probs[idx + 1].item()))
        # Break flat plateaus cleanly at the earliest index
        strictly_better_than_one = (
            (idx == 0 or val > float(b_probs[idx - 1].item()))
            or (idx == total_frames - 1 or val > float(b_probs[idx + 1].item()))
        )
        if left_ok and right_ok and strictly_better_than_one:
            candidates.append(CandidateBoundary(frame_idx=idx, confidence=val))

    # Dedicated cut-point test using `in_unfinished_word_probs` right at the chunk edge `total_frames - 1`!
    cut_unfinished = float(u_probs[-1].item()) >= float(unfinished_cut_threshold)
    if not cut_unfinished:
        return TailBoundaryCandidates(
            candidates=candidates,
            last_active_speech_frame=last_active,
            cut_in_unfinished_word=False,
            ended_at_word_boundary=True,
            unfinished_tail_frames=0,
            unfinished_start_frame=0,
        )

    # Chunk cut sliced mid-word! Pick the rightmost word-onset peak `<= total_frames - 1`
    # (including an onset at `total_frames - 2` when only 40ms of the new word was spoken!).
    # Ch1 supplies the contiguous unfinished suffix.  Its left edge is a
    # conservative lower bound when Ch0's latest onset candidate is late.
    unfinished_start = total_frames - 1
    if unfinished_start_threshold is not None:
        while (unfinished_start > 0
               and float(u_probs[unfinished_start - 1].item()) >= float(unfinished_start_threshold)):
            unfinished_start -= 1
    if candidates:
        onset_frame = max(0, candidates[-1].frame_idx - max(0, int(conv_margin_frames)))
        start_frame = min(onset_frame, unfinished_start) if unfinished_start_threshold is not None else onset_frame
        unfinished_span = min(total_frames, int(max_subword_holdback_frames), total_frames - start_frame)
    else:
        start_frame = unfinished_start
        unfinished_span = min(total_frames, int(max_subword_holdback_frames) // 2)

    return TailBoundaryCandidates(
        candidates=candidates,
        last_active_speech_frame=last_active,
        cut_in_unfinished_word=True,
        ended_at_word_boundary=False,
        unfinished_tail_frames=max(1, unfinished_span),
        unfinished_start_frame=(start_frame if unfinished_start_threshold is not None else None),
    )

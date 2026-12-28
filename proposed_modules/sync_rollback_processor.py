"""Contiguous Commit State Machine, Overdraft-Safe Equal-Budget Control, & Raw-KV Pruning (v4.1 Final).

Critical Refinements in v4.1:
1. Contiguous Waveform Tail Retention:
   Preserves 100% physical waveform continuity (`next_uncommitted_num_samples = actual_resubmitted_frames * 320`)
   with zero interior audio splicing, keeping Whisper's `_speech_context_audio` and `OmniSTEval` clocks exact!
2. Overdraft-Protected Equal-Budget Control (`FixedBudgetHoldbackController`):
   - Conserves short-chunk shortfall (`[3, 50]` frames with budget `6/turn` -> `[2, 10] = 12` exact!);
   - Protects the fixed-holdback baseline from empty-turn overdraft starvation: if an empty pause turn holds
     a 50-frame chunk, `record_actual_resubmitted` records the ground-truth 50 frames in the audit ledger
     `total_actual_resubmitted_frames`, while clamping `_credit_balance >= -max_debt_frames` so the fixed
     baseline is NEVER starved to `0` holdback across the next 7 seconds of active speech!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence, Tuple

import torch
from torch import Tensor


@dataclass(frozen=True)
class CommitPlan:
    """Exact KV-commit slice, contiguous retained sample count, and audited resubmitted frame count."""

    committed_speech_embeds: Tensor
    committed_token_ids: Tensor
    next_uncommitted_num_samples: int
    actual_resubmitted_frames: int
    should_commit_turn_to_kv: bool


@dataclass(frozen=True)
class TurnKVSpan:
    """KV-cache token index ranges for a single committed dialogue turn."""

    turn_start: int
    audio_span: tuple[int, int]
    text_span: tuple[int, int]
    source_frame_span: tuple[int, int] | None = None
    source_turn_index: int | None = None
    source_version: int | None = None


class FixedBudgetHoldbackController:
    """Equal-budget non-selective control audited by *actual re-submitted old frames* without overdraft starvation."""

    def __init__(
        self,
        mean_retain_frames: float,
        *,
        max_carry_multiplier: float = 2.0,
        max_debt_multiplier: float = 1.0,
    ) -> None:
        if mean_retain_frames < 0.0:
            raise ValueError("mean_retain_frames must be non-negative.")
        self.mean_retain_frames = float(mean_retain_frames)
        self.max_carry = float(max_carry_multiplier) * float(mean_retain_frames)
        self.min_credit_floor = -float(max_debt_multiplier) * float(mean_retain_frames)
        self._credit_balance = 0.0
        self.non_final_turns = 0
        self.total_actual_resubmitted_frames = 0

    def reset(self) -> None:
        self._credit_balance = 0.0
        self.non_final_turns = 0
        self.total_actual_resubmitted_frames = 0

    @property
    def empirical_mean_resubmitted_frames(self) -> float:
        if self.non_final_turns <= 0:
            return 0.0
        return float(self.total_actual_resubmitted_frames) / float(self.non_final_turns)

    def next_holdback_frames(self, current_total_frames: int, *, is_final: bool = False) -> int:
        if is_final or current_total_frames <= 0:
            return 0
        self.non_final_turns += 1
        if self.mean_retain_frames <= 0.0:
            return 0

        self._credit_balance = min(self.max_carry, self._credit_balance + self.mean_retain_frames)
        desired = max(0, int(round(self._credit_balance)))
        max_feasible = max(0, int(current_total_frames) - 1)
        actual = min(desired, max_feasible)

        # Deduct ONLY `actual` so short-chunk shortfalls (`[3, 50]` -> `[2, 10]`) carry forward cleanly!
        self._credit_balance = max(self.min_credit_floor, self._credit_balance - float(actual))
        self.total_actual_resubmitted_frames += actual
        return actual

    def reconcile_actual_override(self, planned_frames: int, actual_resubmitted_frames: int) -> None:
        """Audit actual resubmitted frames truthfully while clamping credit floor to avoid 7-turn starvation."""
        delta = int(actual_resubmitted_frames) - int(planned_frames)
        if delta != 0:
            self.total_actual_resubmitted_frames += delta
            self._credit_balance = max(self.min_credit_floor, self._credit_balance - float(delta))


def plan_coordinated_commit_and_retention(
    speech_embeds: Tensor,
    draft_token_ids: Sequence[int],
    *,
    accepted_token_count: int,
    retain_audio_frames: int,
    current_num_samples: int,
    samples_per_frame: int = 320,
    min_commit_audio_frames: int = 4,
    is_final: bool = False,
) -> CommitPlan:
    """Commit `[0, S - retain)` audio + accepted text to KV, and retain contiguous suffix samples."""
    if speech_embeds.ndim != 3 or speech_embeds.size(0) != 1:
        raise ValueError(f"Expected (1, S, D) speech_embeds, got {tuple(speech_embeds.shape)}.")

    total_frames = int(speech_embeds.size(1))
    device = speech_embeds.device
    accepted_ids = list(draft_token_ids[: max(0, int(accepted_token_count))])

    if is_final or total_frames == 0:
        return CommitPlan(
            committed_speech_embeds=speech_embeds,
            committed_token_ids=torch.tensor([accepted_ids], dtype=torch.long, device=device),
            next_uncommitted_num_samples=0,
            actual_resubmitted_frames=0,
            should_commit_turn_to_kv=(total_frames > 0 or len(accepted_ids) > 0),
        )

    safe_retain = max(0, min(int(retain_audio_frames), total_frames))
    consumed_frames = total_frames - safe_retain

    if len(accepted_ids) == 0 and consumed_frames < int(min_commit_audio_frames):
        return CommitPlan(
            committed_speech_embeds=speech_embeds[:, :0, :],
            committed_token_ids=torch.empty((1, 0), dtype=torch.long, device=device),
            next_uncommitted_num_samples=int(current_num_samples),
            actual_resubmitted_frames=total_frames,
            should_commit_turn_to_kv=False,
        )

    retained_samples = min(int(current_num_samples), safe_retain * int(samples_per_frame))
    return CommitPlan(
        committed_speech_embeds=speech_embeds[:, :consumed_frames, :],
        committed_token_ids=torch.tensor([accepted_ids], dtype=torch.long, device=device),
        next_uncommitted_num_samples=retained_samples,
        actual_resubmitted_frames=safe_retain,
        should_commit_turn_to_kv=True,
    )


def slice_raw_dynamic_cache(
    past_key_values: Any,
    keep_ranges: Sequence[Tuple[int, int]],
) -> Any:
    """Slice unrotated Raw-KV `DynamicCache` across arbitrary `(start, end)` token spans."""
    if past_key_values is None:
        return None
    valid_ranges = [(int(s), int(e)) for s, e in keep_ranges if int(e) > int(s)]
    if not valid_ranges:
        return None

    from transformers.cache_utils import DynamicCache

    new_cache = DynamicCache()
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for layer_idx, (k_ten, v_ten) in enumerate(
            zip(past_key_values.key_cache, past_key_values.value_cache)
        ):
            k_cat = torch.cat([k_ten[:, :, s:e, :] for s, e in valid_ranges], dim=2)
            v_cat = torch.cat([v_ten[:, :, s:e, :] for s, e in valid_ranges], dim=2)
            new_cache.update(k_cat, v_cat, layer_idx)
        return new_cache

    if hasattr(past_key_values, "layers"):
        for layer_idx, layer in enumerate(past_key_values.layers):
            k_ten, v_ten = layer.keys, layer.values
            k_cat = torch.cat([k_ten[:, :, s:e, :] for s, e in valid_ranges], dim=2)
            v_cat = torch.cat([v_ten[:, :, s:e, :] for s, e in valid_ranges], dim=2)
            new_cache.update(k_cat, v_cat, layer_idx)
        return new_cache

    raise TypeError(f"Unsupported cache object type: {type(past_key_values)!r}")


def prune_raw_kv_audio_drop_text_keep(
    past_key_values: Any,
    system_cache_len: int,
    turn_spans: Sequence[TurnKVSpan],
    *,
    keep_recent_audio_turns: int = 4,
    max_old_text_tokens: int = 160,
) -> tuple[Any, list[TurnKVSpan]]:
    """Drop bulky old audio KV beyond `keep_recent_audio_turns` while retaining `max_old_text_tokens` of translated text."""
    if len(turn_spans) <= keep_recent_audio_turns:
        return past_key_values, list(turn_spans)

    old_turns = list(turn_spans[:-keep_recent_audio_turns])
    recent_turns = list(turn_spans[-keep_recent_audio_turns:])

    selected_old_text_spans: list[tuple[int, int]] = []
    budget_used = 0
    for span in reversed(old_turns):
        t_s, t_e = span.text_span
        length = max(0, t_e - t_s)
        if length == 0:
            continue
        if budget_used + length <= max_old_text_tokens:
            selected_old_text_spans.append((t_s, t_e))
            budget_used += length
        else:
            remain = max_old_text_tokens - budget_used
            if remain > 0:
                selected_old_text_spans.append((t_e - remain, t_e))
                budget_used += remain
            break
    selected_old_text_spans.reverse()

    keep_ranges: list[tuple[int, int]] = []
    if system_cache_len > 0:
        keep_ranges.append((0, int(system_cache_len)))
    keep_ranges.extend(selected_old_text_spans)

    cursor = sum(e - s for s, e in keep_ranges)
    remapped_recent_turns: list[TurnKVSpan] = []
    for span in recent_turns:
        a_s, a_e = span.audio_span
        t_s, t_e = span.text_span
        keep_ranges.append((a_s, t_e))
        a_len = a_e - a_s
        t_len = t_e - t_s
        new_a = (cursor, cursor + a_len)
        new_t = (cursor + a_len, cursor + a_len + t_len)
        remapped_recent_turns.append(
            TurnKVSpan(turn_start=cursor, audio_span=new_a, text_span=new_t,
                       source_frame_span=span.source_frame_span,
                       source_turn_index=span.source_turn_index,
                       source_version=span.source_version)
        )
        cursor += t_e - a_s

    pruned_cache = slice_raw_dynamic_cache(past_key_values, keep_ranges)
    return pruned_cache, remapped_recent_turns

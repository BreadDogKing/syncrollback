"""Learning Extension (v4 Pre-Freeze Final): Branch-Point EOS & Boundary-Phrase Risk GRPO.

Fixes Reviewer Counterexample #4 (`["央行", "下调了", "利息", EOS]` EOS credit misattribution):
    Suppose after `"央行下调了"`, Rollout A chooses `EOS` (`["央行", "下调了", EOS]`) while
    Rollout B mistakenly continues with `"利息"` and then stops (`["央行", "下调了", "利息", EOS]`).
    - The wrong decision in Rollout B happened at position `2` (choosing `"利息"` over `EOS` right
      after `"央行下调了"`!).
    - Previously, assigning Rollout B's negative boundary advantage `-A` to BOTH `"利息"` (pos 2)
      AND its trailing `EOS` (pos 3) simultaneously lowered `P(EOS | "央行下调了利息")`, perversely
      discouraging the model from stopping once a wrong word was emitted!
    - Fix in v4:
      1. When a turn emits a boundary content phrase `B_k` (`pos b_k .. M-1`) followed by `EOS` (`pos M`):
         `boundary_phrase_advantage` `A_{i,k}^{bnd}` is assigned ONLY to the boundary content tokens
         `pos b_k .. M-1` (whose softmax at `pos b_k` directly competes against emitting `EOS` at `pos b_k`!).
         The post-phrase `EOS` at `pos M` receives `0.0` neutral advantage unless a longer peer rollout
         in the group shares prefix `0..M-1` and tests continuing past `pos M` (prefix-tree branch check!).
      2. When a turn stops earlier (`["央行", "下调了", EOS]` or empty `[EOS]`), its `EOS` sits AT the
         branch point (`pos 2` or `pos 0`) where peer rollouts continued generating content tokens — so
         that branch-point `EOS` receives `A_{i,k}^{bnd}`, directly contrasting "emit `EOS` now" vs.
         "continue generating boundary phrase `B_k`" at the exact same translation prefix!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class TurnStepMetrics:
    """Per-turn breakdown separating interior quality from trailing boundary-phrase risk."""

    boundary_span_starts: list[int]
    turn_mean_utility: list[float]
    turn_boundary_utility: list[float]
    turn_speculative_gap: list[float]
    turn_lag_penalty: list[float]
    turn_interior_return: list[float]
    turn_boundary_return: list[float]


def identify_trailing_boundary_span(
    num_content_tokens: int,
    per_token_peak_frames: Sequence[int] | None = None,
    *,
    boundary_audio_window_frames: int = 12,
    fallback_phrase_tokens: int = 2,
    max_phrase_tokens: int = 6,
) -> int:
    """Return start index `b_start in [0, num_content_tokens)` of trailing boundary phrase `B_k`."""
    if num_content_tokens <= 1:
        return 0

    if per_token_peak_frames is not None and len(per_token_peak_frames) >= num_content_tokens:
        peaks = [int(x) for x in per_token_peak_frames[:num_content_tokens]]
        anchor_peak = max(peaks[-min(num_content_tokens, 3) :])
        floor_frame = anchor_peak - max(1, int(boundary_audio_window_frames))
        b_start = num_content_tokens - 1
        while (
            b_start > 0
            and (num_content_tokens - b_start) < int(max_phrase_tokens)
            and peaks[b_start - 1] >= floor_frame
        ):
            b_start -= 1
        return b_start

    span_len = max(1, min(int(fallback_phrase_tokens), num_content_tokens))
    return num_content_tokens - span_len


def _compute_span_voi_utility(
    pre_lp: Tensor,
    post_lp: Tensor,
    *,
    anticipation_margin: float,
    speculative_risk_weight: float,
) -> tuple[float, float, float]:
    l_pre = float(pre_lp.float().mean().clamp(min=-8.0, max=0.0).item())
    l_post = float(post_lp.float().mean().clamp(min=-8.0, max=0.0).item())
    gap = max(0.0, l_post - l_pre - float(anticipation_margin))
    util = l_post - float(speculative_risk_weight) * gap
    return l_post, gap, util


def compute_value_of_waiting_turn_rewards(
    turn_token_ids: Sequence[Tensor],
    prefix_ref_token_logprobs: Sequence[Tensor],
    post_context_ref_token_logprobs: Sequence[Tensor],
    cumulative_audio_seconds: Sequence[float],
    *,
    global_sequence_reward: float,
    eos_token_id: int,
    turn_token_peak_frames: Sequence[Sequence[int]] | None = None,
    boundary_audio_window_frames: int = 12,
    fallback_phrase_tokens: int = 1,
    boundary_risk_blend: float = 0.70,
    anticipation_margin: float = 0.35,
    speculative_risk_weight: float = 1.0,
    expected_sec_per_target_token: float = 0.28,
    latency_buffer_sec: float = 1.2,
    lag_penalty_weight: float = 0.35,
    utility_weight: float = 1.0,
    global_reward_weight: float = 1.0,
    valid_quality_floor: float = -3.0,
    wait_baseline_utility: float = -0.35,
) -> TurnStepMetrics:
    """Compute per-turn interior and boundary-phrase risk returns."""
    num_turns = len(turn_token_ids)
    if not (
        len(prefix_ref_token_logprobs) == num_turns
        and len(post_context_ref_token_logprobs) == num_turns
        and len(cumulative_audio_seconds) == num_turns
    ):
        raise ValueError("All turn-level input sequences must have identical length K.")

    b_starts: list[int] = []
    mean_utils: list[float] = []
    bound_utils: list[float] = []
    gaps: list[float] = []
    lags: list[float] = []
    int_returns: list[float] = []
    bnd_returns: list[float] = []

    effective_emitted_tokens = 0
    blend = max(0.0, min(1.0, float(boundary_risk_blend)))

    for k in range(num_turns):
        ids_k = turn_token_ids[k].reshape(-1)
        content_mask = ids_k != int(eos_token_id)
        num_content = int(content_mask.sum().item())

        pre_lp = prefix_ref_token_logprobs[k].reshape(-1)
        post_lp = post_context_ref_token_logprobs[k].reshape(-1)
        peaks_k = None if turn_token_peak_frames is None else turn_token_peak_frames[k]

        if num_content > 0 and post_lp.numel() >= num_content and pre_lp.numel() >= num_content:
            b_start = identify_trailing_boundary_span(
                num_content,
                peaks_k,
                boundary_audio_window_frames=boundary_audio_window_frames,
                fallback_phrase_tokens=fallback_phrase_tokens,
            )
            _, _, u_mean = _compute_span_voi_utility(
                pre_lp[:num_content],
                post_lp[:num_content],
                anticipation_margin=anticipation_margin,
                speculative_risk_weight=speculative_risk_weight,
            )
            _, g_tail, u_tail = _compute_span_voi_utility(
                pre_lp[b_start:num_content],
                post_lp[b_start:num_content],
                anticipation_margin=anticipation_margin,
                speculative_risk_weight=speculative_risk_weight,
            )
            if b_start > 0:
                _, _, u_interior = _compute_span_voi_utility(
                    pre_lp[:b_start],
                    post_lp[:b_start],
                    anticipation_margin=anticipation_margin,
                    speculative_risk_weight=speculative_risk_weight,
                )
            else:
                u_interior = u_mean

            if b_start > 0 and u_interior >= valid_quality_floor:
                effective_emitted_tokens += b_start
            if u_tail >= valid_quality_floor:
                effective_emitted_tokens += num_content - b_start

            u_boundary_combined = (1.0 - blend) * u_mean + blend * u_tail
        else:
            b_start = 0
            u_mean = float(wait_baseline_utility)
            u_tail = float(wait_baseline_utility)
            u_interior = float(wait_baseline_utility)
            u_boundary_combined = float(wait_baseline_utility)
            g_tail = 0.0

        covered_sec = effective_emitted_tokens * float(expected_sec_per_target_token)
        excess_lag = max(0.0, float(cumulative_audio_seconds[k]) - covered_sec - float(latency_buffer_sec))
        d_k = -float(lag_penalty_weight) * excess_lag
        glob_term = float(global_reward_weight) * float(global_sequence_reward)

        r_interior = float(utility_weight) * u_interior + d_k + glob_term
        r_boundary = float(utility_weight) * u_boundary_combined + d_k + glob_term

        b_starts.append(b_start)
        mean_utils.append(u_mean)
        bound_utils.append(u_tail)
        gaps.append(g_tail)
        lags.append(d_k)
        int_returns.append(r_interior)
        bnd_returns.append(r_boundary)

    return TurnStepMetrics(
        boundary_span_starts=b_starts,
        turn_mean_utility=mean_utils,
        turn_boundary_utility=bound_utils,
        turn_speculative_gap=gaps,
        turn_lag_penalty=lags,
        turn_interior_return=int_returns,
        turn_boundary_return=bnd_returns,
    )


def _eos_sits_at_higher_scoring_branch_point(
    self_idx: int,
    turn_idx: int,
    content_prefix: list[int],
    peer_content_sequences: list[list[int]],
    bnd_returns_mat: Tensor,
) -> bool:
    """True iff a peer rollout shares `content_prefix`, generated MORE tokens, AND achieved a HIGHER return!"""
    n = len(content_prefix)
    self_ret = float(bnd_returns_mat[self_idx, turn_idx].item())
    for peer_idx, peer in enumerate(peer_content_sequences):
        if (
            len(peer) > n
            and peer[:n] == content_prefix
            and float(bnd_returns_mat[peer_idx, turn_idx].item()) > self_ret
        ):
            return True
    return False


def assign_turn_wise_group_advantages(
    group_turn_token_ids: Sequence[Sequence[Tensor]],
    group_turn_boundary_returns: Sequence[Sequence[float]],
    *,
    eos_token_id: int | None = None,
    group_turn_interior_returns: Sequence[Sequence[float]] | None = None,
    group_boundary_span_starts: Sequence[Sequence[int]] | None = None,
    group_turn_boundary_utilities: Sequence[Sequence[float]] | None = None,
    evidence_sufficiency_floor: float = -0.50,
    eps: float = 1e-6,
    min_group_std: float = 1e-4,
) -> tuple[list[Tensor], bool]:
    """Assign interior, boundary-phrase, and evidence-gated / branch-verified `EOS` advantages."""
    group_size = len(group_turn_token_ids)
    if group_size == 0:
        return [], False
    if len(group_turn_boundary_returns) != group_size:
        raise ValueError("group_turn_boundary_returns length must match group_size.")

    num_turns = len(group_turn_boundary_returns[0])
    bnd_mat = torch.tensor(group_turn_boundary_returns, dtype=torch.float32)
    if bnd_mat.shape != (group_size, num_turns):
        raise ValueError("All rollouts in a group must share the same number of turns K.")

    bnd_means = bnd_mat.mean(dim=0, keepdim=True)
    bnd_stds = bnd_mat.std(dim=0, unbiased=False, keepdim=True)
    informative = bool((bnd_stds.max().item()) >= min_group_std)
    bnd_valid = (bnd_stds >= min_group_std).float()
    bnd_adv = ((bnd_mat - bnd_means) / (bnd_stds + eps)) * bnd_valid

    if group_turn_interior_returns is not None:
        int_mat = torch.tensor(group_turn_interior_returns, dtype=torch.float32)
        int_means = int_mat.mean(dim=0, keepdim=True)
        int_stds = int_mat.std(dim=0, unbiased=False, keepdim=True)
        int_valid = (int_stds >= min_group_std).float()
        int_adv = ((int_mat - int_means) / (int_stds + eps)) * int_valid
    else:
        int_adv = bnd_adv

    # Pre-extract content token lists per `(i, k)` for exact branch-point EOS checking:
    content_by_turn: list[list[list[int]]] = [[] for _ in range(num_turns)]
    has_eos_by_turn: list[list[bool]] = [[] for _ in range(num_turns)]
    for k in range(num_turns):
        for i in range(group_size):
            raw_ids = [int(x) for x in group_turn_token_ids[i][k].reshape(-1).tolist()]
            if eos_token_id is not None and len(raw_ids) > 0 and raw_ids[-1] == int(eos_token_id):
                content_by_turn[k].append(raw_ids[:-1])
                has_eos_by_turn[k].append(True)
            else:
                content_by_turn[k].append(raw_ids)
                has_eos_by_turn[k].append(False)

    token_advantages_list: list[Tensor] = []
    for i in range(group_size):
        per_turn_vecs: list[Tensor] = []
        for k in range(num_turns):
            n_tok = int(group_turn_token_ids[i][k].numel())
            if n_tok <= 0:
                continue

            has_eos = has_eos_by_turn[k][i]
            n_content = n_tok - (1 if has_eos else 0)
            a_bnd = float(bnd_adv[i, k].item())
            a_int = float(int_adv[i, k].item())

            if n_content == 0:
                # Empty `[EOS]` turn: `EOS` at pos 0 IS the wait action -> gets `a_bnd` directly!
                per_turn_vecs.append(torch.full((n_tok,), a_bnd, dtype=torch.float32))
                continue

            b_start = 0
            if group_boundary_span_starts is not None:
                b_start = max(0, min(int(group_boundary_span_starts[i][k]), n_content - 1))

            pieces: list[Tensor] = []
            if b_start > 0:
                pieces.append(torch.full((b_start,), a_int, dtype=torch.float32))
            # Boundary content phrase `b_start .. n_content - 1` gets `a_bnd`:
            pieces.append(torch.full((n_content - b_start,), a_bnd, dtype=torch.float32))

            if has_eos:
                # 1. Positive branch (`a_bnd > 0`): only reward trailing `EOS` if the boundary phrase itself
                #    was evidence-sufficient (prevents rewarding `EOS` after the "least-bad" rash guess!).
                # 2. Negative branch (`a_bnd <= 0`): only penalize trailing `EOS` if a peer rollout sharing
                #    the exact same prefix continued generating AND achieved a strictly higher return!
                if eos_token_id is None:
                    eos_adv = a_bnd
                elif a_bnd > 0.0:
                    sufficient = True
                    if group_turn_boundary_utilities is not None:
                        sufficient = float(group_turn_boundary_utilities[i][k]) >= float(evidence_sufficiency_floor)
                    eos_adv = a_bnd if sufficient else 0.0
                else:
                    beaten_by_continuation = _eos_sits_at_higher_scoring_branch_point(
                        i, k, content_by_turn[k][i], content_by_turn[k], bnd_mat
                    )
                    eos_adv = a_bnd if beaten_by_continuation else 0.0
                pieces.append(torch.tensor([eos_adv], dtype=torch.float32))

            per_turn_vecs.append(torch.cat(pieces, dim=0))

        if per_turn_vecs:
            token_advantages_list.append(torch.cat(per_turn_vecs, dim=0))
        else:
            token_advantages_list.append(torch.empty(0, dtype=torch.float32))

    return token_advantages_list, informative


def compute_turn_delta_grpo_loss(
    new_log_probs: Tensor,
    old_log_probs: Tensor,
    token_advantages: Tensor,
    ref_log_probs: Tensor | None = None,
    *,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_coef: float = 0.02,
) -> dict[str, Tensor]:
    """Token-level asymmetric-clipped GRPO/DAPO policy loss with non-negative Schulman KL."""
    if not (new_log_probs.shape == old_log_probs.shape == token_advantages.shape):
        raise ValueError(
            f"Shape mismatch: new={tuple(new_log_probs.shape)}, "
            f"old={tuple(old_log_probs.shape)}, adv={tuple(token_advantages.shape)}."
        )
    if new_log_probs.numel() == 0:
        zero = new_log_probs.sum() * 0.0
        return {"loss": zero, "pg_loss": zero, "kl": zero}

    adv = token_advantages.to(device=new_log_probs.device, dtype=new_log_probs.dtype).detach()
    log_ratio = new_log_probs - old_log_probs.to(device=new_log_probs.device).detach()
    ratio = torch.exp(log_ratio)

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv
    pg_loss = -torch.minimum(unclipped, clipped).mean()

    kl = torch.zeros((), device=new_log_probs.device, dtype=new_log_probs.dtype)
    if kl_coef > 0.0 and ref_log_probs is not None:
        ref_lp = ref_log_probs.to(device=new_log_probs.device).detach()
        diff = ref_lp - new_log_probs
        kl = (torch.exp(diff.clamp(max=10.0)) - diff - 1.0).mean()

    total_loss = pg_loss + float(kl_coef) * kl
    return {"loss": total_loss, "pg_loss": pg_loss, "kl": kl}

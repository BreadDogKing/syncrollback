"""Fast-DOA Alignment, Explicit Stop Observables, & Contiguous Prosody-Preserving Retention (v4.1 Final).

Incorporates both Peer-Review Diagnostics AND Critical Speech/RL Safeguards:
1. Observable Stop Actions vs. Trivial Dialogue-EOS Base Rate:
   - `stop_reason in {EOS, MAX_TOKENS, END_OF_STREAM}` & `model_emitted_eos` exclude `MAX_TOKENS` cap hits.
   - Because dialogue LLMs emit `<|im_end|>` (`EOS`) on ~99.8% of turns (even after hallucinating half-words!),
     we explicitly expose the two TRUE waiting observables:
       * `immediate_eos_wait`: emitted `EOS` at step 0 (`raw_draft_token_count == 0`);
       * `pre_tail_safe_eos`: emitted `EOS` AND the model's raw draft completely avoided grounding in the
         broken mid-word tail without needing external truncation!
2. Prosody-Preserving Clause Flush on Long Pauses (`>= 600ms`, `clause_flush_silence_frames = 30`):
   - Never excises interior silence to splice two non-adjacent audio spans together (which destroys
     sentence-boundary prosody and distorts continuous waveform timestamps!).
   - Instead, when trailing silence reaches `>= 600ms` (a true prosodic clause/utterance endpoint), triggers
     `clause_pause_flushed = True` (`retain_audio_frames = 0`, flushing the completed clause cleanly);
     for short `< 600ms` intra-phrase pauses, retains a 100% contiguous suffix `[relisten_start_frame, S)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .coverage_state import DEFAULT_READBACK_HEADS
from .word_completeness_probe import CandidateBoundary, TailBoundaryCandidates


class GenerationStopReason(str, Enum):
    """Observable reason why autoregressive generation terminated on Turn `k`."""

    EOS = "eos"
    MAX_TOKENS = "max_tokens"
    END_OF_STREAM = "end_of_stream"


@dataclass(frozen=True)
class CoordinatedBoundaryDecision:
    """Complete per-turn record of model stopping observables and contiguous tail retention."""

    stop_reason: GenerationStopReason
    model_emitted_eos: bool          # Necessary condition (`stop_reason == EOS`), excludes `MAX_TOKENS`
    immediate_eos_wait: bool         # True zero-token wait (`model_emitted_eos and raw_draft == 0`)
    pre_tail_safe_eos: bool          # Emitted `EOS` AND raw draft avoided broken tail without external cut!
    clause_pause_flushed: bool       # True iff `>= 600ms` trailing pause triggered clean clause flush
    raw_draft_token_count: int
    accepted_token_count: int
    external_rule_truncated: bool
    tail_relisten_justified: bool
    consumed_audio_frontier: int
    relisten_start_frame: int        # Contiguous suffix `[relisten_start_frame, S)` enters Turn `k+1`
    retain_audio_frames: int         # `S - relisten_start_frame`
    high_conf_anticipation_used: bool
    per_token_tail_mass: list[float]
    per_token_peak_frame: list[int]


def compute_tail_attention_mass(
    draft_to_audio_attn: Tensor,
    protected_tail_frames: int,
    *,
    median_filter_width: int = 3,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Compute per-token `TailMass` on `[S - protected_tail_frames, S)` and smoothed peak frame."""
    if draft_to_audio_attn.ndim != 2:
        raise ValueError(
            f"Expected 2D (M, S) attention matrix, got {tuple(draft_to_audio_attn.shape)}."
        )
    num_tokens, num_audio = draft_to_audio_attn.shape
    device = draft_to_audio_attn.device
    if num_tokens == 0 or num_audio == 0:
        empty_f = torch.empty(0, dtype=torch.float32, device=device)
        empty_i = torch.empty(0, dtype=torch.long, device=device)
        return empty_f, empty_i

    attn = draft_to_audio_attn.float().clamp_min(0.0)
    if median_filter_width > 1 and num_audio >= median_filter_width:
        pad = median_filter_width // 2
        padded = F.pad(attn.unsqueeze(1), (pad, pad), mode="replicate").squeeze(1)
        windows = padded.unfold(dimension=-1, size=median_filter_width, step=1)
        smoothed = windows.median(dim=-1).values
    else:
        smoothed = attn

    peak_frames = smoothed.argmax(dim=-1)
    if protected_tail_frames <= 0:
        return torch.zeros(num_tokens, dtype=torch.float32, device=device), peak_frames

    cutoff = max(0, num_audio - int(protected_tail_frames))
    total_audio_mass = attn.sum(dim=-1).clamp_min(eps)
    tail_mass = attn[:, cutoff:].sum(dim=-1) / total_audio_mass
    return tail_mass, peak_frames


def estimate_consumed_audio_frontier(
    committed_to_audio_attn: Tensor,
    *,
    coverage_quantile: float = 0.85,
    eps: float = 1e-8,
) -> int:
    """Estimate rightmost audio frame `s_cov` (`0 <= s_cov <= S`) consumed by committed tokens."""
    if committed_to_audio_attn.ndim != 2:
        raise ValueError("committed_to_audio_attn must have shape (N_committed, S).")
    num_committed, num_audio = committed_to_audio_attn.shape
    if num_committed == 0 or num_audio == 0:
        return 0

    attn = committed_to_audio_attn.float().clamp_min(0.0)
    row_sums = attn.sum(dim=-1, keepdim=True)
    valid_rows = row_sums.squeeze(-1) > eps
    if not bool(valid_rows.any().item()):
        return 0

    norm_attn = attn[valid_rows] / row_sums[valid_rows].clamp_min(eps)
    cdf = torch.cumsum(norm_attn, dim=-1)
    reached = (cdf >= float(coverage_quantile)).float()
    quantile_frames = reached.argmax(dim=-1)
    return min(num_audio, int(quantile_frames.max().item()) + 1)


def select_contiguous_relisten_start(
    num_audio_frames: int,
    consumed_frontier: int,
    boundary_info: TailBoundaryCandidates,
    *,
    max_retain_audio_frames: int = 35,
    min_unconsumed_phrase_frames: int = 4,
    clause_flush_silence_frames: int = 30,
    snap_tolerance_frames: int = 4,
    conv_margin_frames: int = 1,
) -> tuple[int, bool]:
    """Select contiguous `[relisten_start_frame, S)` start index and `clause_pause_flushed` flag.

    Prosodic Clause-Flush Rule (`clause_flush_silence_frames = 30` -> `600ms`):
        If trailing silence `num_audio_frames - last_active_speech_frame >= 30` (`>= 600ms`),
        the speaker has completed an utterance/clause pause! Rather than splicing across a 600ms+
        silence gap (which corrupts prosody and time alignment) or wasting 35 frames on dead silence,
        we flush the completed clause (`relisten_start = S`, `clause_pause_flushed = True`).
    """
    if num_audio_frames <= 0:
        return 0, False

    speech_end = min(num_audio_frames, max(0, int(boundary_info.last_active_speech_frame)))
    trailing_silence = max(0, num_audio_frames - speech_end)

    if (not boundary_info.cut_in_unfinished_word) and trailing_silence >= int(clause_flush_silence_frames):
        return num_audio_frames, True

    unconsumed_active = max(0, speech_end - int(consumed_frontier))
    need_midword = boundary_info.cut_in_unfinished_word and (boundary_info.unfinished_tail_frames > 0)
    need_phrase = unconsumed_active >= int(min_unconsumed_phrase_frames)

    if not need_midword and not need_phrase:
        return num_audio_frames, False

    min_allowed_start = max(0, num_audio_frames - int(max_retain_audio_frames))
    desired_starts: list[int] = []
    if need_midword:
        desired_starts.append(max(0, num_audio_frames - int(boundary_info.unfinished_tail_frames)))
    if need_phrase:
        desired_starts.append(max(0, int(consumed_frontier)))

    target_start = max(min_allowed_start, min(desired_starts))

    snap_lo = max(min_allowed_start, target_start - int(snap_tolerance_frames) * 2)
    snap_hi = min(num_audio_frames - 1, target_start + int(snap_tolerance_frames))
    viable: list[CandidateBoundary] = [
        c for c in boundary_info.candidates if snap_lo <= c.frame_idx <= snap_hi
    ]
    if need_midword:
        midword_ceiling = num_audio_frames - max(1, int(boundary_info.unfinished_tail_frames) - conv_margin_frames)
        viable = [c for c in viable if c.frame_idx <= midword_ceiling]

    if viable:
        best = max(
            viable,
            key=lambda c: c.confidence - 0.03 * abs(c.frame_idx - target_start),
        )
        chosen_start = max(min_allowed_start, best.frame_idx - max(0, int(conv_margin_frames)))
        return min(num_audio_frames, chosen_start), False

    return min(num_audio_frames, target_start), False


def coordinate_text_commit_and_tail_retention(
    draft_token_ids: Sequence[int],
    draft_token_probs: Sequence[float],
    draft_to_audio_attn: Tensor,
    *,
    boundary_info: TailBoundaryCandidates,
    allow_external_draft_truncation: bool = True,
    stop_reason: GenerationStopReason | None = None,
    max_retain_audio_frames: int = 35,
    min_unconsumed_phrase_frames: int = 4,
    clause_flush_silence_frames: int = 30,
    tail_mass_threshold: float = 0.20,
    min_long_subword_frames: int = 12,
    high_conf_override_prob: float = 0.92,
    coverage_quantile: float = 0.85,
    eos_token_id: int | None = None,
    is_final: bool = False,
    is_word_start_fn: Callable[[int, str], bool] | None = None,
    decode_token_fn: Callable[[int], str] | None = None,
) -> CoordinatedBoundaryDecision:
    """Coordinate text commitment and contiguous `[relisten_start_frame, S)` retention."""
    has_trailing_eos = (
        eos_token_id is not None
        and len(draft_token_ids) > 0
        and draft_token_ids[-1] == eos_token_id
    )
    raw_content_len = len(draft_token_ids) - (1 if has_trailing_eos else 0)

    if is_final:
        resolved_reason = GenerationStopReason.END_OF_STREAM
    elif stop_reason is not None:
        resolved_reason = stop_reason
    elif has_trailing_eos:
        resolved_reason = GenerationStopReason.EOS
    else:
        resolved_reason = GenerationStopReason.MAX_TOKENS

    emitted_eos = resolved_reason == GenerationStopReason.EOS
    num_audio = int(draft_to_audio_attn.size(1)) if draft_to_audio_attn.ndim == 2 else 0
    protected_tail = int(boundary_info.unfinished_tail_frames)

    if is_final:
        return CoordinatedBoundaryDecision(
            stop_reason=resolved_reason,
            model_emitted_eos=emitted_eos,
            immediate_eos_wait=False,
            pre_tail_safe_eos=False,
            clause_pause_flushed=False,
            raw_draft_token_count=raw_content_len,
            accepted_token_count=raw_content_len,
            external_rule_truncated=False,
            tail_relisten_justified=False,
            consumed_audio_frontier=num_audio,
            relisten_start_frame=num_audio,
            retain_audio_frames=0,
            high_conf_anticipation_used=False,
            per_token_tail_mass=[0.0] * raw_content_len,
            per_token_peak_frame=[0] * raw_content_len,
        )

    if raw_content_len == 0:
        r_start, flushed = select_contiguous_relisten_start(
            num_audio_frames=num_audio,
            consumed_frontier=0,
            boundary_info=boundary_info,
            max_retain_audio_frames=max_retain_audio_frames,
            min_unconsumed_phrase_frames=1,
            clause_flush_silence_frames=clause_flush_silence_frames,
        )
        retain = max(0, num_audio - r_start)
        return CoordinatedBoundaryDecision(
            stop_reason=resolved_reason,
            model_emitted_eos=emitted_eos,
            immediate_eos_wait=emitted_eos,
            pre_tail_safe_eos=emitted_eos and boundary_info.cut_in_unfinished_word,
            clause_pause_flushed=flushed,
            raw_draft_token_count=0,
            accepted_token_count=0,
            external_rule_truncated=False,
            tail_relisten_justified=retain > 0,
            consumed_audio_frontier=0,
            relisten_start_frame=r_start,
            retain_audio_frames=retain,
            high_conf_anticipation_used=False,
            per_token_tail_mass=[],
            per_token_peak_frame=[],
        )

    attn_slice = draft_to_audio_attn[:raw_content_len]
    tail_mass_t, peak_t = compute_tail_attention_mass(attn_slice, protected_tail)
    tail_mass_list = [float(x) for x in tail_mass_t.detach().cpu().tolist()]
    peak_list = [int(x) for x in peak_t.detach().cpu().tolist()]

    accepted = raw_content_len
    truncated = False
    anticipation_used = False
    raw_touched_broken_tail = False
    safe_frontier = max(0, num_audio - protected_tail)

    if protected_tail > 0 and num_audio > 0:
        for idx in range(raw_content_len):
            hits_tail = (
                tail_mass_list[idx] >= tail_mass_threshold or peak_list[idx] >= safe_frontier
            )
            if not hits_tail:
                continue

            raw_touched_broken_tail = True
            prob = float(draft_token_probs[idx]) if idx < len(draft_token_probs) else 0.0
            if (
                protected_tail >= min_long_subword_frames
                and prob >= high_conf_override_prob
            ):
                anticipation_used = True
                continue

            if allow_external_draft_truncation:
                accepted = idx
                truncated = True
                break

    if (
        truncated
        and accepted > 0
        and accepted < raw_content_len
        and is_word_start_fn is not None
        and decode_token_fn is not None
    ):
        first_rejected_piece = decode_token_fn(draft_token_ids[accepted])
        while accepted > 0 and not is_word_start_fn(draft_token_ids[accepted], first_rejected_piece):
            accepted -= 1
            first_rejected_piece = decode_token_fn(draft_token_ids[accepted])

    consumed_frontier = estimate_consumed_audio_frontier(
        attn_slice[:accepted],
        coverage_quantile=coverage_quantile,
    )

    if anticipation_used and not truncated:
        r_start, flushed = num_audio, False
    else:
        r_start, flushed = select_contiguous_relisten_start(
            num_audio_frames=num_audio,
            consumed_frontier=consumed_frontier,
            boundary_info=boundary_info,
            max_retain_audio_frames=max_retain_audio_frames,
            min_unconsumed_phrase_frames=min_unconsumed_phrase_frames,
            clause_flush_silence_frames=clause_flush_silence_frames,
        )

    retain_frames = max(0, num_audio - r_start)
    # True boundary restraint metric: emitted EOS AND raw draft never touched broken tail (or legitimately anticipated)!
    pre_tail_safe = (
        emitted_eos
        and boundary_info.cut_in_unfinished_word
        and ((not raw_touched_broken_tail) or (anticipation_used and not truncated))
    )

    return CoordinatedBoundaryDecision(
        stop_reason=resolved_reason,
        model_emitted_eos=emitted_eos,
        immediate_eos_wait=False,
        pre_tail_safe_eos=pre_tail_safe,
        clause_pause_flushed=flushed,
        raw_draft_token_count=raw_content_len,
        accepted_token_count=accepted,
        external_rule_truncated=truncated,
        tail_relisten_justified=retain_frames > 0,
        consumed_audio_frontier=consumed_frontier,
        relisten_start_frame=r_start,
        retain_audio_frames=retain_frames,
        high_conf_anticipation_used=anticipation_used and not truncated,
        per_token_tail_mass=tail_mass_list,
        per_token_peak_frame=peak_list,
    )


class FastDOAObserver:
    """Observe exact post-token Readback rows and source-mapped audio KV spans."""

    def __init__(self, selected_heads: Sequence[tuple[int, int]] = DEFAULT_READBACK_HEADS) -> None:
        if not selected_heads:
            raise ValueError("selected_heads must contain at least one (layer_idx, head_idx) pair.")
        self.selected_heads = [(int(layer), int(head)) for layer, head in selected_heads]
        self.heads_by_layer: dict[int, list[int]] = {}
        for layer, head in self.selected_heads:
            self.heads_by_layer.setdefault(layer, []).append(head)
        self._audio_start = 0
        self._audio_end = 0
        self._audio_spans: list[dict[str, int | None]] = []
        self._step_head_attns: dict[tuple[int, int], list[Tensor]] = {}
        self.observer_abstain = False
        self._active = False

    def start_turn(self, audio_start_pos: int, audio_end_pos: int, *,
                   audio_spans: Sequence[dict[str, int | None]] | None = None) -> None:
        if audio_end_pos <= audio_start_pos:
            raise ValueError(f"Invalid audio span [{audio_start_pos}, {audio_end_pos}).")
        self._audio_start, self._audio_end = int(audio_start_pos), int(audio_end_pos)
        self._audio_spans = list(audio_spans or [{
            "kv_start": int(audio_start_pos), "kv_end": int(audio_end_pos),
            "source_start_frame": None, "source_end_frame": None,
            "turn_index": -1, "version": -1,
        }])
        self._step_head_attns = {pair: [] for pair in self.selected_heads}
        self.observer_abstain = False
        self._active = True

    def stop_turn(self) -> None:
        self._active = False

    @torch.no_grad()
    def record_rotated_qk(self, layer_idx: int, query_states: Tensor, key_states: Tensor,
                          scaling: float | None = None) -> None:
        if not self._active or layer_idx not in self.heads_by_layer:
            return
        q_heads, kv_heads = int(query_states.size(1)), int(key_states.size(1))
        if q_heads % kv_heads:
            raise ValueError(f"Incompatible GQA heads: H_q={q_heads}, H_kv={kv_heads}.")
        q = query_states[:1, :, -1:, :]
        group = q_heads // kv_heads
        scale = float(scaling) if scaling is not None else 1.0/math.sqrt(int(query_states.size(-1)))
        expected = sum(int(span["kv_end"])-int(span["kv_start"]) for span in self._audio_spans)
        for head in self.heads_by_layer[layer_idx]:
            kv_head = head//group
            # Outer decoder autocast can downcast matmul despite explicit float inputs.
            with torch.amp.autocast(device_type=q.device.type, enabled=False):
                logits = torch.matmul(q[0, head].float(), key_states[0, kv_head].float().T)*scale
                probs = torch.softmax(logits, dim=-1).squeeze(0)
            parts = []
            for span in self._audio_spans:
                lo, hi = int(span["kv_start"]), int(span["kv_end"])
                if 0 <= lo < hi <= probs.numel():
                    parts.append(probs[lo:hi])
            audio = torch.cat(parts) if parts else probs[:0]
            if audio.numel() != expected:
                self.observer_abstain = True
                audio = torch.zeros(expected, device=probs.device, dtype=probs.dtype)
            self._step_head_attns[(layer_idx, head)].append(audio.detach())

    def _mapped_spans(self) -> list[dict[str, int | None]]:
        out, column = [], 0
        for span in self._audio_spans:
            lo, hi = max(0,int(span["kv_start"])), min(int(span["kv_end"]),self._audio_end)
            if hi <= lo:
                continue
            source_start, source_end = span.get("source_start_frame"), span.get("source_end_frame")
            if source_start is not None and source_end is not None:
                source_start = int(source_start)+(lo-int(span["kv_start"]))
                source_end = source_start+(hi-lo)
            width = hi-lo
            out.append(dict(kv_start=lo,kv_end=hi,column_start=column,column_end=column+width,
                            source_start_frame=source_start,source_end_frame=source_end,
                            turn_index=int(span.get("turn_index",-1)),
                            version=int(span.get("version",-1))))
            column += width
        return out

    def _collect_exact(self, n: int) -> tuple[Tensor, Tensor, list[dict[str, int | None]]]:
        current_len = max(0,self._audio_end-self._audio_start)
        maps = self._mapped_spans()
        total = sum(int(x["column_end"])-int(x["column_start"]) for x in maps)
        zero_current = torch.zeros((max(0,n),current_len),dtype=torch.float32)
        zero_heads = torch.zeros((len(self.selected_heads),max(0,n),total),dtype=torch.float32)
        if self.observer_abstain or n < 0 or current_len <= 0:
            self.observer_abstain = True
            return zero_current, zero_heads, []
        expected = n+1
        rows=[]
        for pair in self.selected_heads:
            steps=self._step_head_attns.get(pair,[])
            if len(steps) != expected:
                self.observer_abstain=True
                return zero_current,zero_heads,[]
            if n:
                rows.append(torch.stack(steps[1:n+1],dim=0))
        if n == 0:
            per_head=zero_heads
        else:
            try:
                per_head=torch.stack(rows,dim=0)
            except RuntimeError:
                self.observer_abstain=True
                return zero_current,zero_heads,[]
        current=zero_current
        current_map=next((x for x in maps if x["kv_start"]==self._audio_start
                          and x["kv_end"]==self._audio_end),None)
        if current_map is None:
            self.observer_abstain=True
            return zero_current,zero_heads,[]
        mean=per_head.mean(0)
        current=mean[:,int(current_map["column_start"]):int(current_map["column_end"])]
        return current,per_head,maps

    def collect_draft_to_audio_attention(self, num_generated_tokens: int) -> Tensor:
        current,_,_=self._collect_exact(num_generated_tokens)
        return current

    def collect_draft_readback(self, num_generated_tokens: int):
        _,per_head,maps=self._collect_exact(num_generated_tokens)
        if self.observer_abstain:
            return torch.zeros((max(0,num_generated_tokens),0)),per_head,[]
        return per_head.mean(0),per_head,maps


def calibrate_top_alignment_heads(
    all_head_audio_attns: Tensor,
    gold_frame_spans: Sequence[tuple[int, int]],
    *,
    top_k: int = 6,
    border_tolerance_frames: int = 2,
) -> list[tuple[int, int]]:
    """Select Top-K `(layer_idx, head_idx)` alignment heads on word-aligned dev samples."""
    num_layers, num_heads, num_tokens, num_audio = all_head_audio_attns.shape
    if len(gold_frame_spans) != num_tokens:
        raise ValueError("gold_frame_spans length must match N_tokens.")

    scores = torch.zeros((num_layers, num_heads), dtype=torch.float32)
    peaks = all_head_audio_attns.argmax(dim=-1)

    for tok_idx, (s_f, e_f) in enumerate(gold_frame_spans):
        lo = max(0, int(s_f) - border_tolerance_frames)
        hi = min(num_audio, int(e_f) + border_tolerance_frames)
        if hi <= lo:
            continue
        in_span_mass = all_head_audio_attns[:, :, tok_idx, lo:hi].sum(dim=-1)
        total_audio_mass = all_head_audio_attns[:, :, tok_idx, :].sum(dim=-1).clamp_min(1e-8)
        hit = ((peaks[:, :, tok_idx] >= lo) & (peaks[:, :, tok_idx] < hi)).float()
        scores += 0.6 * hit + 0.4 * (in_span_mass / total_audio_mass)

    scores /= max(1, num_tokens)
    flat_top = torch.topk(scores.reshape(-1), k=min(top_k, num_layers * num_heads)).indices.tolist()
    return [(idx // num_heads, idx % num_heads) for idx in flat_top]


def commit_flags(stop_reason: str, raw_draft, accepted) -> dict[str, bool]:
    """Keep the model's stop action separate from the user's visible turn."""
    return dict(immediate_eos_wait=stop_reason == "eos" and len(raw_draft) == 0,
                all_draft_truncated=len(raw_draft) > 0 and len(accepted) == 0,
                empty_committed_turn=len(accepted) == 0)


def _risk_suffix(state, words, candidates, end, acoustic, probs, tau_commit, flush):
    """Peel two adjacent risk intervals without ever skipping an accepted unit.

    A budget edge partitions draft risk only. It never establishes a permanent
    boundary or counts as evidence of coverage in the acoustic ledger.
    """
    m = len(probs)
    evidence = []
    if not candidates or flush or not words:
        return m, evidence, False

    def covered(a, b):
        return any(c.state == "COVERED" and c.start_frame <= a and c.end_frame >= b
                   for c in state.cells.values())

    def check(word, a, b, reason):
        share = float(word.distribution[a:b].sum())
        p = min(probs[i] for i in word.indices)
        anchored = bool(word.weight and a <= word.peak < b and share >= .35)
        return dict(rows=list(word.indices), peak=word.peak, interval=[a, b],
                    mass=word.audio_mass, mad=word.mad, share=share, min_prob=p,
                    reliable=bool(word.weight), reason=reason,
                    risky=anchored and (reason == "OPEN_TAIL" or p < tau_commit))

    tail = candidates[-1]
    a, b = tail.start_frame, tail.end_frame
    remaining = len(words)
    if acoustic:
        boundary = max(a, end-min(acoustic, 35))
        while remaining:
            item = check(words[remaining-1], boundary, end, "OPEN_TAIL")
            evidence.append(item)
            if not item["risky"]:
                break
            m = item["rows"][0]
            remaining -= 1
        if boundary > a:
            b = min(b, boundary)
        elif len(candidates) > 1:
            left = candidates[-2]
            a, b = left.start_frame, left.end_frame
        else:
            return m, evidence, False

    if end-a <= 35 and a < b and not covered(a, b):
        while remaining:
            item = check(words[remaining-1], a, b, "closed_uncertain")
            evidence.append(item)
            if not item["risky"]:
                break
            m = item["rows"][0]
            remaining -= 1

    diagnostic = False
    if not acoustic and len(candidates) > 1 and remaining:
        left = candidates[-2]
        a, b = left.start_frame, left.end_frame
        if end-a <= 35 and not covered(a, b):
            diagnostic = check(words[remaining-1], a, b, "closed_uncertain")["risky"]
    return m, evidence, diagnostic


def _unit_text(unit, parts):
    if not unit.indices:
        return ""
    first, last = min(unit.indices), max(unit.indices) + 1
    before, after = parts[first], parts[last]
    return after[len(before):] if after.startswith(before) else after


def _split_tail_total(state, candidates, end, peak, max_frames, flush, flush_frames):
    """Read the accepted history once and score a temporary split of its open tail."""
    from .coverage_state import evaluate_span, suffix

    spans = [(item.start_frame, item.end_frame, item.open_tail) for item in candidates]
    if not spans or not spans[-1][2]:
        return min(max_frames, state.suggested_tail(end, max_frames=max_frames)[0]), False
    start, stop, _ = spans[-1]
    if not start < peak < stop:
        return min(max_frames, state.suggested_tail(end, max_frames=max_frames)[0]), False

    spans[-1:] = [(start, peak, False), (peak, stop, True)]
    history = tuple((tuple(batch), tuple(changes))
                    for batch, changes, *_ in state.history)
    states = []
    for a, b, opened in spans:
        status, _, _ = evaluate_span(
            (a, b, opened), history, soft=True, gamma=state.gamma, e_max=state.e_max,
            theta_low=state.theta_low, theta_high=state.theta_high)
        states.append((a, b, status))
    left, _ = suffix(states, end)
    total = min(max_frames, max(0, end-left))
    if states and end-states[-1][1] >= flush_frames:
        total = 0
    return total, True


def _risk_suffix_v3(state, words, candidates, end, acoustic, probs, tau_commit, flush, parts):
    """Scan a continuous risky suffix with a 35-frame closed-segment window."""
    from .coverage_state import suffix

    m = len(probs)
    evidence = []
    details = dict(new_checks=[], particle_lookback=[], anchor_checks=[],
                   probability_checks=[], conflict_abstentions=[],
                   unreachable_prewindow_risks=[], actual_truncations=[])
    if not candidates or flush or not words:
        return m, evidence, False, details

    def covered(a, b):
        return any(c.state == "COVERED" and c.start_frame <= a and c.end_frame >= b
                   for c in state.cells.values())

    def check(word, a, b, reason, *, windowed=False, full_start=None):
        scan_start = max(a, end-35) if windowed else a
        scan_end = b
        share = float(word.distribution[max(0, scan_start):max(0, scan_end)].sum())
        full_start = a if full_start is None else full_start
        outside_end = min(b, end-35)
        outside_share = (float(word.distribution[max(0, full_start):max(0, outside_end)].sum())
                         if full_start < end-35 else 0.0)
        total_outside_share = float(word.distribution[:max(0, end-35)].sum())
        full_share = float(word.distribution[max(0, full_start):max(0, b)].sum())
        p = min(probs[i] for i in word.indices)
        anchored = bool(word.weight and scan_start <= word.peak < scan_end and share >= .35)
        full_anchored = bool(word.weight and full_start <= word.peak < b and full_share >= .35)
        probability_pass = p < tau_commit if reason != "OPEN_TAIL" else None
        row = dict(rows=list(word.indices), text=_unit_text(word, parts), peak=word.peak,
                   interval=[a, b], scan_interval=[scan_start, scan_end], mass=word.audio_mass,
                   mad=word.mad, share=share, full_segment_share=full_share,
                   outside_window_share=outside_share,
                   total_outside_window_share=total_outside_share,
                   min_prob=p, reliable=bool(word.weight), anchored=anchored,
                   full_segment_danger=full_anchored and probability_pass is True,
                   probability_pass=probability_pass, reason=reason,
                   risky=anchored and (reason == "OPEN_TAIL" or probability_pass))
        details["new_checks"].append(dict(row))
        details["anchor_checks"].append(dict(rows=row["rows"], text=row["text"],
            peak=row["peak"], interval=row["scan_interval"], share=share, anchored=anchored))
        details["probability_checks"].append(dict(rows=row["rows"], text=row["text"],
            min_prob=p, tau_commit=tau_commit,
            applied=reason != "OPEN_TAIL", passed=probability_pass))
        return row

    def can_look_back(particle, core):
        particle_text = _unit_text(particle, parts)
        core_text = _unit_text(core, parts)
        if particle.weight or particle_text not in {"的", "地", "得", "了", "着", "过"}:
            return False, particle_text, core_text
        if not particle.indices or not core.indices:
            return False, particle_text, core_text
        if max(core.indices)+1 != min(particle.indices) or not core_text:
            return False, particle_text, core_text
        punctuation = set("，。！？；：、,.!?;:()（）[]【】\"'“”‘’")
        if (any(mark in core_text+particle_text for mark in punctuation)
                or "\n" in core_text+particle_text or "\r" in core_text+particle_text
                or "\ufffd" in core_text+particle_text):
            return False, particle_text, core_text
        return True, particle_text, core_text

    tail = candidates[-1]
    a, b = tail.start_frame, tail.end_frame
    remaining = len(words)
    if acoustic:
        boundary = max(a, end-min(acoustic, 35))
        while remaining:
            item = check(words[remaining-1], boundary, end, "OPEN_TAIL")
            evidence.append(item)
            if not item["risky"]:
                break
            m = item["rows"][0]
            remaining -= 1
        if boundary > a:
            b = min(b, boundary)
        elif len(candidates) > 1:
            left = candidates[-2]
            a, b = left.start_frame, left.end_frame
        else:
            return m, evidence, False, details

    if a < b and b > end-35 and not covered(a, b):
        scan_start = max(a, end-35)
        particle_lookback_used = False
        while remaining:
            word = words[remaining-1]
            text = _unit_text(word, parts)
            if (not word.weight and text in {"的", "地", "得", "了", "着", "过"}
                    and remaining >= 2 and not particle_lookback_used):
                core = words[remaining-2]
                allowed, particle_text, core_text = can_look_back(word, core)
                if allowed:
                    particle_lookback_used = True
                    core_item = check(core, scan_start, b, "particle_core_lookback",
                                      windowed=True, full_start=a)
                    lookback = dict(particle=particle_text, particle_rows=list(word.indices),
                                    core=core_text, core_rows=list(core.indices),
                                    core_risky=core_item["risky"], action="truncate_suffix"
                                    if core_item["risky"] else "keep_boundary")
                    details["particle_lookback"].append(lookback)
                    if a < end-35 and core_item["outside_window_share"] >= .35:
                        if core_item["risky"] and core_item["full_segment_danger"]:
                            details["conflict_abstentions"].append(dict(
                                rows=core_item["rows"], text=core_item["text"],
                                scan_interval=core_item["scan_interval"],
                                total_outside_window_share=core_item["total_outside_window_share"],
                                original_segment_outside_window_share=core_item["outside_window_share"],
                                original_segment_window_share=core_item["full_segment_share"]-
                                    core_item["outside_window_share"],
                                original_candidate_interval=[a, b],
                                action="keep_existing_right_truncation"))
                            break
                        if not core_item["risky"] and core_item["full_segment_danger"]:
                            details["unreachable_prewindow_risks"].append(dict(
                                rows=core_item["rows"], text=core_item["text"],
                                scan_interval=core_item["scan_interval"],
                                total_outside_window_share=core_item["total_outside_window_share"],
                                original_segment_outside_window_share=core_item["outside_window_share"],
                                original_segment_window_share=core_item["full_segment_share"]-
                                    core_item["outside_window_share"],
                                original_candidate_interval=[a, b],
                                reason="full_segment_danger_peak_outside_visible_window"))
                    if core_item["risky"]:
                        evidence.append(core_item)
                        m = core_item["rows"][0]
                        remaining -= 2
                        continue
                    break
            item = check(word, scan_start, b, "closed_uncertain", windowed=True, full_start=a)
            outside_overlap = a < end-35 and item["outside_window_share"] >= .35
            outside_conflict = outside_overlap and item["risky"] and item["full_segment_danger"]
            if outside_conflict:
                details["conflict_abstentions"].append(dict(
                    rows=item["rows"], text=item["text"], scan_interval=item["scan_interval"],
                    total_outside_window_share=item["total_outside_window_share"],
                    original_segment_outside_window_share=item["outside_window_share"],
                    original_segment_window_share=item["full_segment_share"]-
                        item["outside_window_share"],
                    original_candidate_interval=[a, b], action="keep_existing_right_truncation"))
                break
            if outside_overlap and not item["risky"] and item["full_segment_danger"]:
                details["unreachable_prewindow_risks"].append(dict(
                    rows=item["rows"], text=item["text"], scan_interval=item["scan_interval"],
                    total_outside_window_share=item["total_outside_window_share"],
                    original_segment_outside_window_share=item["outside_window_share"],
                    original_segment_window_share=item["full_segment_share"]-
                        item["outside_window_share"],
                    original_candidate_interval=[a, b],
                    reason="full_segment_danger_peak_outside_visible_window"))
            evidence.append(item)
            if not item["risky"]:
                break
            m = item["rows"][0]
            remaining -= 1
        if m < len(probs):
            details["actual_truncations"].append(dict(accepted_tokens=m,
                truncated_tokens=len(probs)-m, interval=[a, b]))

    diagnostic = False
    if not acoustic and len(candidates) > 1 and remaining:
        left = candidates[-2]
        a, b = left.start_frame, left.end_frame
        if end-a <= 35 and not covered(a, b):
            diagnostic = check(words[remaining-1], max(a, end-35), b,
                               "closed_uncertain", windowed=True)["risky"]
    return m, evidence, diagnostic, details


def coordinate_semantic_turn(
    state, *, policy, turn_index, source_start, old_end, activity, unfinished, onsets,
    acoustic_frames, draft_ids, probabilities, parts, readback, per_head, maps,
    stop_reason, first_step_stop_prob, acoustic_fallback=False, final=False, abstain=False,
    empty_policy="E0", tau_commit=.5, tau_hes=None, flush_frames=30,
):
    """One causal transition for both saved Readback replay and live streaming."""
    from .coverage_state import CandidateWordSpan, budget, empty_extension, online_segments, units

    rollback_policies = {"sync_rollback_full", "sync_rollback_v1", "sync_rollback_v2",
                         "sync_rollback_v3"}
    versioned_policies = {"sync_rollback_v1", "sync_rollback_v2", "sync_rollback_v3"}
    if policy not in {"semantic_only", "sync_holdback_no_trunc"} | rollback_policies:
        raise ValueError("Unknown semantic policy")
    if empty_policy not in ("E0", "E1", "E2") or not 0 <= tau_commit <= 1:
        raise ValueError("Invalid semantic configuration")
    if empty_policy == "E2" and (tau_hes is None or not 0 <= tau_hes <= 1):
        raise ValueError("E2 requires a calibrated hesitation threshold")
    n, size = len(draft_ids), len(activity)
    if len(probabilities) != n or len(parts) != n+1 or not all(0 <= p <= 1 for p in probabilities):
        raise ValueError("Invalid token evidence")
    end = source_start + size
    half = bool(size and unfinished[-1] >= .5)
    flush = not half and size >= flush_frames and max(activity[-flush_frames:]) < .5
    prior = dict(cells=state.snapshot(), committed_text=list(state.committed_text),
                 semantic_status=state.semantic_status)
    # Splice the re-encoded tail once. A chunk boundary by itself cannot close
    # a continuous voiced segment. Keep prior edge/onset information at the seam.
    if source_start > len(state.activity) or source_start < 0:
        raise ValueError("Non-contiguous source timeline")
    vad = state.activity[:source_start] + list(activity)
    edge = state.unfinished[:source_start] + list(unfinished)
    peaks = {t for t in state.onsets if t < source_start} | {source_start+i for i in onsets}
    candidates = [CandidateWordSpan(a, b, opened)
                  for a, b, opened in online_segments(vad, peaks, edge)]
    # A cut in a half word with a weak final Ch2 frame still gets the C2 guard.
    audio, _ = state._mapped_audio(readback, per_head, maps, n)
    abstain = abstain or audio is None
    m, risk, penultimate = n, [], False
    scan_details = {}
    if not final and n and not abstain and policy in rollback_policies:
        words = units(audio, parts, state.low, state.high, merge_cosine=state.merge_cosine)
        if policy == "sync_rollback_v3":
            m, risk, penultimate, scan_details = _risk_suffix_v3(
                state, words, candidates, end, acoustic_frames, probabilities,
                tau_commit, flush, parts)
        else:
            m, risk, penultimate = _risk_suffix(state, words, candidates, end, acoustic_frames,
                                   probabilities, tau_commit, flush)
    accepted = list(draft_ids[:m])
    changes = [(source_start, old_end)] if source_start < old_end else []
    pieces = [y[len(x):] if y.startswith(x) else y[len(x.rstrip("�")):]
              for x, y in zip(parts, parts[1:])]
    update = state.update_from_readback(
        turn_index=turn_index, draft_token_ids=draft_ids, accepted_token_ids=accepted,
        token_texts=pieces, decoded_parts=parts, readback=readback, per_head_readback=per_head,
        column_maps=maps, candidates=candidates, reencoded_intervals=changes,
        observer_abstain=abstain, global_segments=True)
    state.activity, state.unfinished, state.onsets = vad, edge, peaks
    total, gaps = state.suggested_tail(end, max_frames=min(size, 35),
                                      flush_silence_frames=flush_frames) if end else (0, [])
    reason = "uncovered_suffix"
    if final or flush:
        total = 0
        reason = "final" if final else "flush"
    elif not n:
        # E0 is a model-empty turn. A rejected draft still needs a re-listen.
        total, reason = 0, "E0"
        if empty_policy == "E1" or (empty_policy == "E2" and 1-first_step_stop_prob >= tau_hes):
            local = [(max(0, a-source_start), b-source_start, status)
                     for a, b, status in state.intervals() if b > source_start]
            total, reason = empty_extension(local, activity, set(onsets), half)
        elif empty_policy == "E2":
            reason = "below_hesitation_threshold"
    elif abstain:
        total, reason = 0, "observer_abstain"
    elif m < n:
        hits = [item for item in risk if item["risky"]]
        total = max(total, end-min(item["interval"][0] for item in hits))
        reason = hits[-1]["reason"]
    a = 0 if policy == "semantic_only" or final or flush else acoustic_frames
    a, e, r = budget(a, total, size)
    retention = dict(R0=r, R1=r, R2=r, R=r, split_applied=False,
                     split_peak=None, protected_length=a, budget_J=None,
                     selected_unit_peak=None)
    v3_conflict_abstained = bool(scan_details.get("conflict_abstentions"))
    split_guard = (policy in versioned_policies and not final and not flush and n > 0
                   and not abstain and m == n and bool(state.history))
    peak = source_start + max(onsets) if onsets and not acoustic_fallback else None
    if split_guard and peak is not None and not v3_conflict_abstained:
        split_total, split_applied = _split_tail_total(
            state, candidates, end, peak, min(size, 35), flush, flush_frames)
        if split_applied:
            _, _, r1 = budget(a, split_total, size)
            retention.update(R1=r1, split_applied=True, split_peak=peak)
            if policy == "sync_rollback_v1" and r1 < r:
                r = r1
            elif policy in {"sync_rollback_v2", "sync_rollback_v3"} and r1 < r:
                hits = [item for item in risk if item["risky"]]
                protected_length = max([a] + [end-item["interval"][0] for item in hits])
                J = [end-retention["R0"], end-protected_length]
                accepted_batch = state.history[-1][0]
                eligible = [unit for unit in accepted_batch
                            if unit.weight > 0 and J[0] <= unit.peak < J[1]]
                if eligible:
                    selected = max(eligible, key=lambda unit: unit.peak)
                    p = selected.peak
                    r2 = min(retention["R0"], max(protected_length, r1, end-p-1))
                    retention.update(R2=r2, protected_length=protected_length, budget_J=J,
                                     selected_unit_peak=p)
                    r = r2
    e = max(0, r-a)
    retention["R"] = r
    return dict(raw_draft=list(draft_ids), accepted_prefix=accepted, truncated_suffix=list(draft_ids[m:]),
                a_frames=a, e_frames=e, R_frames=r, keep_audio_frames=size-r,
                selection=dict(a=a, e=e, total=r, suggested_total=total, interior_gap=gaps,
                               reasons=(list(dict.fromkeys(x["reason"] for x in hits)) if m < n else [reason]),
                               empty_policy=empty_policy, retention=retention),
                clause_pause_flushed=bool(flush and not final), semantic_status="UNKNOWN",
                history_snapshot=prior, coverage_update=update, interior_gap=gaps,
                coverage_state=dict(cells=state.snapshot(), committed_text=list(state.committed_text),
                                    semantic_status="UNKNOWN"),
                risk_evidence=risk, penultimate_closed_risk=penultimate, anticipation_used=False,
                first_step_stop_prob=first_step_stop_prob, policy_version=policy,
                v3_scan=scan_details,
                **commit_flags(stop_reason, draft_ids, accepted))

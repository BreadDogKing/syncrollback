"""Stage 1 Unified Streaming Runner for four matched-control policies.

Executes strictly controlled streaming SimulST inference on identical audio arrival
timestamps, model weights, decoding parameters, and truncation switch:
  1. `no_retain`: Fixed-Dialogue baseline (`R_k = 0` every turn).
  2. `fixed_holdback`: Equal-budget fixed-tail baseline (`FixedBudgetHoldbackController`),
     optionally auto-calibrated (`--match-budget-from <selective_dir>/turn_audit.jsonl`)
     to match the exact actual mean re-submitted old frames at LLM input!
  3. `repeated_input`: Same fixed-budget carry controller, but commits the carried tail
     into KV before re-submitting it on the next turn.
  4. `selective_retain`: SyncRollback v4.1 (3-channel `WordCompletenessProbe` + `FastDOAObserver`
     + `plan_coordinated_commit_and_retention` + optional asymmetric Raw-KV pruning).

Outputs inside `--output-dir`:
  - `instances.omnisteval.jsonl`: Standard `OmniSTEval` long-form / utterance prediction log
    with both Computation-Unaware (`CU`) and Computation-Aware (`CA`) emission timestamps.
  - `turn_audit.jsonl`: Per-turn fine-grained telemetry including actual re-submitted old frames
    at LLM input, `GenerationStopReason`, `immediate_eos_wait`, `pre_tail_safe_eos`,
    `external_rule_truncated`, `clause_pause_flushed`, `long_pause_unconsumed_flag`, and
    exact `[char_start, char_end)` spans for XCOMET boundary error-span attribution.
  - `run_summary.json`: Aggregated run statistics & actual LLM-input budget accounting.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proposed_modules.adaptive_acoustic import AcousticDetector, C2_SHA256, PRESETS, tail_probabilities
from proposed_modules.backbone_simulsense import WhisperQwenSTModel  # noqa: E402
from proposed_modules.coverage_state import AudioColumnMap, CoverageState, DEFAULT_READBACK_HEADS  # noqa: E402
from proposed_modules.device_compat import (  # noqa: E402
    peak_memory_gb,
    resolve_device,
    synchronize_device,
)
from proposed_modules.fast_doa_observer import (  # noqa: E402
    commit_flags, coordinate_semantic_turn,
    FastDOAObserver,
    coordinate_text_commit_and_tail_retention,
)
from proposed_modules.sync_rollback_processor import (  # noqa: E402
    FixedBudgetHoldbackController,
    plan_coordinated_commit_and_retention,
)
from proposed_modules.word_completeness_probe import (  # noqa: E402
    WordCompletenessProbe,
    extract_tail_boundary_candidates,
)
from stage01.stage1_sharding import partition_records, summarize_stage1_run  # noqa: E402
from stage01.train_probe import load_wav_segment  # noqa: E402
from stage01.causal_boundaries import CAP, CHUNK, FRAME, acoustic_plan, reference_cut
from stage01.ddev_review import resolve_ddev_run_config
from stage01.k6_controls import check_receipts, control_schedule
from stage01.k6_guards import BodyRecovery, SpeechDebt, restrict_tail

logger = logging.getLogger(__name__)


def load_probe_checkpoint(ckpt_path: str | Path, device: torch.device) -> WordCompletenessProbe:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = payload.get("config", {"encoder_dim": 1280, "hidden_dim": 256, "kernel_size": 3})
    probe = WordCompletenessProbe(**cfg)
    probe.load_state_dict(payload["state_dict"])
    return probe.to(device).eval()


def load_selected_heads(heads_json: str | Path) -> List[Tuple[int, int]]:
    data = json.loads(Path(heads_json).read_text(encoding="utf-8"))
    raw = data["selected_heads"] if isinstance(data, dict) else data
    count = len(DEFAULT_READBACK_HEADS)
    heads = [(int(layer), int(head)) for layer, head in raw[:count]]
    if len(set(heads)) != count or any(min(pair) < 0 for pair in heads):
        raise ValueError("Expected six distinct ranked Readback heads")
    if len(raw) > count:
        logger.info("Using only the first six ranked Readback heads")
    return heads


def _actual_mean_resubmitted_frames(audit_rows: Sequence[Dict[str, Any]]) -> float:
    non_final_turn_count = sum(1 for row in audit_rows if not row.get("is_final_turn", False))
    if not non_final_turn_count:
        raise ValueError('No receiving turns for budget matching')
    return float(
        sum(int(row.get("actual_resubmitted_old_frames", 0)) for row in audit_rows)
        / non_final_turn_count
    )


def compute_actual_mean_resubmitted_frames(audit_jsonl: str | Path) -> float:
    """Average actual old frames received across eligible originating turns (`K - 1`)."""
    audit_rows = [
        json.loads(line)
        for line in Path(audit_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return _actual_mean_resubmitted_frames(audit_rows)


ROLLBACK_POLICIES = {"sync_rollback_full", "sync_rollback_v1", "sync_rollback_v2",
                     "sync_rollback_v3"}
SEMANTIC_POLICIES = {"semantic_only", "sync_holdback_no_trunc"} | ROLLBACK_POLICIES
VERSIONED_POLICIES = {"sync_rollback_v1", "sync_rollback_v2", "sync_rollback_v3"}


ADAPTIVE_POLICIES = {"probe_only", "repeated_input_c2", "pre_decode_c2", "selective_retain",
                     "sync_holdback_no_trunc"} | ROLLBACK_POLICIES


def configure_acoustics(args) -> Optional[AcousticDetector]:
    """Resolve new CLI experiments once, preserving frozen protocols and controls."""
    eligible = args.policy in ADAPTIVE_POLICIES and not args.frozen_protocol_json
    mode = args.acoustic_mode or ("balanced" if eligible else "legacy")
    if args.chunk_ms is None:
        args.chunk_ms = 1000 if mode == "legacy" else 960
    if mode == "legacy":
        if args.acoustic_model_dir:
            raise ValueError("Acoustic model directory supplied for a control or legacy run")
        return None
    if not eligible or args.probe_trigger != .5 or (args.chunk_ms, args.max_retain_frames) != (960, CAP):
        raise ValueError("Adaptive acoustics require an unfrozen acoustic arm, 960 ms, cap 35 and no trigger override")
    if not args.probe_ckpt:
        args.probe_ckpt = str(REPO_ROOT / "runs/en_zh_960ms_3track_20261214_r1/train_r1/npu_run/C2.pt")
    if sha256(Path(args.probe_ckpt).read_bytes()).hexdigest() != C2_SHA256:
        raise ValueError("Adaptive acoustics require the frozen C2 checkpoint")
    default_dir = ("runs/acoustic_runner_20261227_r1/trees" if np.lib.NumpyVersion(np.__version__) < "2.0.0"
                   else "runs/acoustic_onset_adaptive_20261227_r1")
    folder = args.acoustic_model_dir or REPO_ROOT / default_dir
    return AcousticDetector(Path(folder), mode)


def _decoded_parts(tokenizer, token_ids):
    parts = [""]
    for end in range(1, len(token_ids)+1):
        try:
            current = tokenizer.decode(token_ids[:end], skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
        except TypeError:
            current = tokenizer.decode(token_ids[:end], skip_special_tokens=True)
        parts.append(current)
    return parts


def _split_emission_units(text: str, tgt_lang: str) -> List[str]:
    if not text:
        return []
    if tgt_lang.lower() in {"zh", "ja", "ko"}:
        return [ch for ch in text if not ch.isspace()]
    return [tok for tok in text.strip().split() if tok]


def _defer_empty_default(override: Optional[bool], *, frozen: bool = False) -> bool:
    # Frozen receipts stay exact. New runs defer any turn that commits no text.
    if override is not None:
        return override
    return not frozen


def _wait_limit(limit, defer_empty, acoustic_detector, probe, wait_probe):
    if limit is None:
        limit = 0
    if type(limit) is not int or limit < 0:
        raise ValueError("empty_wait_turns must be a non-negative integer")
    if limit and (not defer_empty or (probe is None and wait_probe is None)):
        raise ValueError("Empty-turn recovery requires deferral and C2 activity")
    return limit


def _recovery_thresholds(stop_ceiling, candidate_floor):
    if (not np.isfinite(stop_ceiling) or not 0.0 <= stop_ceiling <= 1.0
            or not np.isfinite(candidate_floor) or not 0.0 <= candidate_floor <= 1.0):
        raise ValueError("EOS recovery thresholds must be in [0, 1]")
    return float(stop_ceiling), float(candidate_floor)


def _encode_pending(
    model: WhisperQwenSTModel,
    context_wav: np.ndarray,
    cur_samples: int,
    defer_empty: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
    """Keep the full pending prefix even when it outgrows Whisper's 30 s window."""
    block = 15 * model.sample_rate
    if not defer_empty or cur_samples <= block or len(context_wav) <= 2 * block:
        raw, adapted = model.encode_speech_with_raw_states(
            context_wav=context_wav, cur_samples=cur_samples)
        return raw, adapted, getattr(model, "last_speech_slice", None)

    # Leave up to 15 s for left context. Full blocks end on the 20 ms grid.
    start = len(context_wav) - cur_samples
    segments, raw_parts, adapted_parts = [], [], []
    for left in range(start, len(context_wav), block):
        right = min(left + block, len(context_wav))
        raw, adapted = model.encode_speech_with_raw_states(
            context_wav=context_wav[:right], cur_samples=right-left)
        info = getattr(model, "last_speech_slice", None)
        if info:
            origin = info["encoder_start_sample"] + info["raw_start_frame"] * model.samples_per_frame
            if origin != left or info["raw_end_frame"] - info["raw_start_frame"] != raw.shape[1]:
                raise ValueError("Discontinuous deferred Whisper slice")
        segments.append(dict(start_sample=left, end_sample=right, frames=raw.shape[1], slice=info))
        raw_parts.append(raw)
        adapted_parts.append(adapted)
    raw = torch.cat(raw_parts, dim=1)
    return raw, torch.cat(adapted_parts, dim=1), dict(
        encoder_start_sample=start, raw_start_frame=0, raw_end_frame=raw.shape[1],
        encoder_segments=segments)


def stream_single_utterance(
    model: WhisperQwenSTModel,
    wav: np.ndarray,
    *,
    utt_id: str,
    tgt_lang: str,
    policy: str,
    chunk_ms: int = 1000,
    max_new_tokens: int = 48,
    probe: Optional[WordCompletenessProbe] = None,
    observer: Optional[FastDOAObserver] = None,
    fixed_mean_frames: float = 15.0,
    max_retain_frames: int = 35,
    enable_external_tail_truncation: bool = False,
    natural_end: bool = True,
    max_kv_len: Optional[int] = None,
    clause_flush_silence_frames: int = 30,
    word_intervals: Optional[Sequence[Sequence[int]]] = None,
    mfa_error: Optional[str] = None,
    fixed_quotas: Optional[Sequence[int]] = None,
    probe_trigger: float = 0.5,
    acoustic_detector: Optional[AcousticDetector] = None,
    open_empty: bool = False,
    max_open_empty_turns: int = 8,
    defer_empty: Optional[bool] = None,
    empty_wait_turns: Optional[int] = 0,
    wait_probe: Optional[WordCompletenessProbe] = None,
    recovery_stop_ceiling: float = 0.50,
    recovery_candidate_floor: float = 0.05,
    empty_policy: str = "E0",
    tau_commit: float = .5,
    tau_hes: Optional[float] = None,
    coverage_options: Optional[dict] = None,
    strict_receipts: bool = False,
    tail_guard: Optional[str] = None,
    extra_limit: int = 12,
    body_recovery: Optional[BodyRecovery] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run one full streaming utterance/talk and return `(omnisteval_instance, turn_audit_rows)`."""
    if type(natural_end) is not bool:
        raise ValueError("natural_end must identify a real end or a cropped window")
    strict_receipts = strict_receipts or getattr(model, "requires_source_receipts", False)
    sr = model.sample_rate
    spf = model.samples_per_frame  # 320 samples = 20 ms
    chunk_samples = max(spf, int(round(sr * (chunk_ms / 1000.0))))
    # Direct safety/verification callers pass locked per-turn quotas without a manifest hash.
    if open_empty:
        if defer_empty or empty_wait_turns or max_kv_len or max_open_empty_turns != 8:
            raise ValueError("Open-Empty requires limit 8, no deferral, no recovery and unpruned KV")
        defer_empty = False
    defer_empty = _defer_empty_default(defer_empty, frozen=fixed_quotas is not None)
    empty_wait_turns = _wait_limit(empty_wait_turns, defer_empty, acoustic_detector, probe, wait_probe)
    recovery_stop_ceiling, recovery_candidate_floor = _recovery_thresholds(
        recovery_stop_ceiling, recovery_candidate_floor)
    if defer_empty and chunk_samples % spf:
        raise ValueError("Empty-turn carry requires frame-aligned chunks")
    total_samples = len(wav)
    if fixed_quotas is not None:
        if (policy not in {"fixed_holdback", "repeated_input", "pre_decode_fixed"}
                or len(fixed_quotas) != max(0, (total_samples - 1) // chunk_samples)
                or any(type(n) is not int or not 0 <= n <= max_retain_frames for n in fixed_quotas)):
            raise ValueError("Invalid predetermined fixed quotas")
    pre_decode = policy in {"pre_decode_c2", "pre_decode_fixed", "pre_decode_mfa"}
    online = policy in {"probe_only", "repeated_input_c2", "pre_decode_c2"}
    if not 0 <= probe_trigger <= 1 or (not online and probe_trigger != 0.5):
        raise ValueError("Invalid probe trigger or policy")
    if acoustic_detector is not None:
        if policy not in ADAPTIVE_POLICIES or probe is None or probe_trigger != .5:
            raise ValueError("Adaptive mode requires a C2 acoustic policy without a trigger override")
        if (sr, chunk_samples, spf, max_retain_frames) != (16000, CHUNK, FRAME, CAP):
            raise ValueError("Adaptive mode requires 16 kHz, 960 ms, 20 ms frames and cap 35")
    if tail_guard is not None or body_recovery is not None:
        if (defer_empty or empty_wait_turns or acoustic_detector is None
                or acoustic_detector.mode != "balanced" or probe is None):
            raise ValueError("Development guards require balanced C2 without legacy recovery or deferral")
        strict_receipts = True
    if tail_guard is not None:
        if (tail_guard not in ("closed", "revoked") or type(extra_limit) is not int
                or not 0 <= extra_limit <= 12 or policy not in ("sync_rollback_full", "sync_holdback_no_trunc")
                or (tail_guard == "revoked" and policy != "sync_rollback_full")):
            raise ValueError("Invalid development tail protection")
    debt = None
    if body_recovery is not None:
        if policy != "probe_only" or not isinstance(body_recovery, BodyRecovery):
            raise ValueError("Body recovery requires probe_only and explicit thresholds")
        debt = SpeechDebt(body_recovery, model.tokenizer, model._stop_token_ids)
    semantic_policy = policy in SEMANTIC_POLICIES
    independent = online or policy in {"mfa_word_holdback", "pre_decode_fixed", "pre_decode_mfa"}
    if independent:
        if enable_external_tail_truncation or observer is not None:
            raise ValueError('Independent policies forbid truncation and observer')
        if online != (probe is not None):
            raise ValueError('Online acoustic policies require a probe')
        if (chunk_samples, spf, max_retain_frames) != (CHUNK, FRAME, CAP):
            raise ValueError('Exploratory policies require 960 ms, 20 ms frames and cap 35')
        if policy in {'mfa_word_holdback', 'pre_decode_mfa'} and not word_intervals and not mfa_error:
            raise ValueError('Missing MFA input without an exclusion reason')

    if semantic_policy:
        if policy in {"semantic_only", "sync_holdback_no_trunc"}:
            enable_external_tail_truncation = False
        elif not enable_external_tail_truncation:
            raise ValueError(f"{policy} requires draft truncation")
        if probe is None or observer is None:
            raise ValueError("SyncRollback policies require C2 and a Readback observer")
        if (chunk_samples, spf, max_retain_frames) != (CHUNK, FRAME, CAP):
            raise ValueError("SyncRollback requires 960 ms chunks and a 35-frame cap")
    if policy == "selective_retain" and (probe is None or observer is None):
        raise ValueError("`selective_retain` requires both a probe and an attention observer.")
    if enable_external_tail_truncation and (probe is None or observer is None):
        raise ValueError(
            "Shared external tail truncation requires both a probe and an attention observer "
            "for every policy."
        )

    state = model.init_streaming_state(tgt_lang)
    coverage_state = CoverageState(**(coverage_options or {})) if semantic_policy else None
    fixed_ctrl = (
        FixedBudgetHoldbackController(mean_retain_frames=fixed_mean_frames)
        if policy in {"fixed_holdback", "repeated_input", "pre_decode_fixed"}
        else None
    )

    carried_samples = 0
    empty_streak = 0
    cursor = 0
    turn_idx = 0
    prev_ca_finish_ms = 0.0

    emitted_text_parts: List[str] = []
    emitted_units: List[str] = []
    emission_cu_ms: List[float] = []
    emission_ca_ms: List[float] = []
    turn_audits: List[Dict[str, Any]] = []
    char_cursor = 0
    previous_draft_interval: Optional[Tuple[int, int]] = None

    while cursor < total_samples or (turn_idx == 0 and total_samples == 0):
        next_cursor = min(total_samples, cursor + chunk_samples)
        is_final_turn = next_cursor >= total_samples
        # The last window always drains audio. A crop must not signal the end of speech.
        speech_ended = is_final_turn and natural_end
        new_samples = next_cursor - cursor

        # Exact LLM input span for this turn: `[cursor - carried_samples, next_cursor)`
        actual_resubmitted_old_frames = int(round(carried_samples / float(spf)))
        cur_samples = carried_samples + new_samples
        context_wav = wav[:next_cursor]
        chunk_end_ms = 1000.0 * (next_cursor / float(sr))

        synchronize_device(model.device)
        t0 = time.perf_counter()

        raw_whisper_states, adapted_embeds, slice_info = _encode_pending(
            model, context_wav, cur_samples, defer_empty)
        S = int(adapted_embeds.shape[1])
        received = {}
        source_verified = bool(slice_info and cur_samples and
                               all(part.get("slice") for part in slice_info.get("encoder_segments", [])))
        if strict_receipts and not source_verified:
            raise ValueError("Missing measured source coordinates")
        if slice_info and cur_samples:
            if any(type(slice_info.get(k)) is not int or slice_info[k] < 0
                   for k in ("encoder_start_sample", "raw_start_frame", "raw_end_frame")):
                raise ValueError("Invalid source coordinates")
            origin = slice_info["encoder_start_sample"]
            raw_start = origin + slice_info["raw_start_frame"] * spf
            if (S != int(raw_whisper_states.shape[1])
                    or S != slice_info["raw_end_frame"] - slice_info["raw_start_frame"]):
                raise ValueError("Raw and adapted speech lengths disagree")
            old = min(S, max(0, (cursor - raw_start) // spf))
            if strict_receipts and (raw_start != cursor - carried_samples or old * spf != carried_samples
                                    or abs(raw_start + S * spf - next_cursor) >= spf
                                    or (not is_final_turn and raw_start + S * spf != next_cursor)):
                raise ValueError("Measured source slice differs from the pending input")
            actual_resubmitted_old_frames = old
            received = dict(**slice_info, raw_slice_start_sample=raw_start, adapted_valid_frames=S,
                            llm_old_end_sample=raw_start + old * spf, carried_samples=carried_samples,
                            whisper_left_context=cursor - carried_samples - origin,
                            rounding_samples=raw_start + S * spf - next_cursor)

        if defer_empty and (received.get("raw_slice_start_sample", cursor-carried_samples)
                            != cursor-carried_samples or S < carried_samples // spf
                            or (not is_final_turn and S * spf != cur_samples)):
            raise ValueError("Deferred audio was lost or duplicated")

        # Run one shared acoustic boundary analysis for truncation and policy diagnostics.
        boundary_info = None
        channels = None
        selection = {}
        probe_channels = None
        if probe is not None and S > 0 and not (independent and is_final_turn):
            channels = torch.stack(probe.predict_probs(raw_whisper_states), dim=1).detach().float().cpu()
            p_b, p_u, p_a = channels.unbind(1)
            if semantic_policy:
                probe_channels = channels[0].tolist()
            boundary_info = extract_tail_boundary_candidates(
                p_b[0].cpu(),
                p_u[0].cpu(),
                p_a[0].cpu(),
                max_subword_holdback_frames=CAP,
                unfinished_cut_threshold=probe_trigger,
                unfinished_start_threshold=probe_trigger,
            )

        acoustic_audit = {}
        adaptive = None
        if acoustic_detector is not None:
            requested = 0
            if not is_final_turn:
                if (boundary_info is None or raw_whisper_states.shape[1] != S
                        or channels.shape != (1, 3, S) or S * spf != cur_samples or S < 48):
                    raise ValueError("Invalid adaptive C2 slice or carry")
                # C2 ran on the entire slice. Only the final 40 valid probabilities
                # enter the detector, even after several deferred 48-frame chunks.
                tail = tail_probabilities(tuple(p[:, -48:] for p in (p_b, p_u, p_a)), [48])
                requested = int(acoustic_detector.predict(tail)[0])
                if not 0 <= requested <= CAP:
                    raise ValueError("Invalid adaptive frame count")
            adaptive = dict(planned=requested, raw_frames=requested, peak=None, margin=0, fallback=False)
            acoustic_audit = dict(acoustic_mode=acoustic_detector.mode, adaptive_active=requested > 0,
                                  adaptive_requested_frames=requested,
                                  c2_has_candidate=bool(boundary_info and boundary_info.candidates))
            if actual_resubmitted_old_frames * FRAME != carried_samples:
                raise ValueError("Adaptive old-frame receipt mismatch")

        preplanned_retain_frames = 0
        draft_embeds = adapted_embeds
        if pre_decode and not is_final_turn:
            if policy == "pre_decode_c2":
                selection = adaptive or dict(acoustic_plan(boundary_info, S), trigger=probe_trigger)
            elif policy == "pre_decode_mfa":
                reference = reference_cut(word_intervals, next_cursor)
                required = reference['required'] or 0
                selection = dict(raw_frames=required, planned=min(required, CAP, S),
                                 fallback=not word_intervals, reason=mfa_error,
                                 insufficient=required > min(CAP, S))
            else:
                if fixed_quotas is None:
                    raise ValueError("pre_decode_fixed requires a frozen per-cut schedule")
                preplanned = min(S, fixed_quotas[turn_idx])
                selection = dict(raw_frames=preplanned, planned=preplanned, reason="fixed_schedule")
            preplanned_retain_frames = int(selection["planned"])
            draft_embeds = adapted_embeds[:, :S - preplanned_retain_frames, :]

        source_start_sample = int(received.get("raw_slice_start_sample", cursor-carried_samples))
        source_frame_start = source_start_sample // spf
        observe_draft = policy == "selective_retain" or semantic_policy or enable_external_tail_truncation
        recover = False
        active_frames = None
        if empty_wait_turns and empty_streak >= empty_wait_turns and not is_final_turn:
            # Check recent speech in the visible input, never the withheld tail.
            # Fixed controls use C2 only for activity, not to choose the quota.
            if channels is not None:
                activity = channels[0, 2]
            else:
                activity = wait_probe.predict_probs(raw_whisper_states)[2][0].detach().float().cpu()
            visible = int(draft_embeds.shape[1])
            active_frames = int((activity[:visible][-96:] >= .5).sum().item())
            recover = active_frames >= 8
        offer_body = False
        if debt is not None and not is_final_turn:
            offer_body = debt.observe(source_frame_start, channels[0, 2].tolist(), final=False)
        draft_out = model.draft_turn(
            state=state, adapted_speech_embeds=draft_embeds,
            observer=observer if observe_draft else None,
            max_new_tokens=max_new_tokens, is_final_turn=speech_ended,
            source_frame_start=source_frame_start,
            **({"body_recovery": debt} if offer_body else {}),
            **({"recover_empty": True, "recovery_stop_ceiling": recovery_stop_ceiling,
                "recovery_candidate_floor": recovery_candidate_floor} if recover else {}),
        )
        if int(draft_out.num_audio_frames_in_turn) != int(draft_embeds.shape[1]):
            raise ValueError("Draft receipt differs from the acoustic prefix passed to draft_turn")

        # Policy decision: how many draft tokens to commit & how many tail frames to retain
        boundary_decision = None
        has_attention_evidence = draft_out.draft_to_audio_attn is not None
        observer_abstain = bool(getattr(draft_out, "observer_abstain", False))
        first_step_stop_prob = float(getattr(draft_out, "first_step_stop_prob", 0.0))
        sampling_temperature = float(getattr(draft_out, "sampling_temperature", 0.0))
        effective_external_truncation = enable_external_tail_truncation and not observer_abstain
        if not independent and not semantic_policy and not is_final_turn and boundary_info is not None:
            if effective_external_truncation and not has_attention_evidence:
                raise RuntimeError("Shared external tail truncation requires draft-to-audio attention.")
            attn_mat = (
                draft_out.draft_to_audio_attn
                if has_attention_evidence
                else torch.zeros((len(draft_out.draft_token_ids), S), dtype=torch.float32)
            )
            coordination_info = boundary_info
            if adaptive is not None:
                coordination_info = replace(boundary_info, cut_in_unfinished_word=requested > 0,
                                            ended_at_word_boundary=requested == 0, unfinished_tail_frames=requested)
            boundary_decision = coordinate_text_commit_and_tail_retention(
                draft_token_ids=draft_out.draft_token_ids,
                draft_token_probs=draft_out.draft_token_probs,
                draft_to_audio_attn=attn_mat,
                boundary_info=coordination_info,
                allow_external_draft_truncation=effective_external_truncation,
                stop_reason=draft_out.stop_reason,
                max_retain_audio_frames=max_retain_frames,
                clause_flush_silence_frames=clause_flush_silence_frames,
            )
        if not semantic_policy and effective_external_truncation and not is_final_turn and boundary_decision is None:
            raise RuntimeError("Shared external tail truncation requires per-turn boundary evidence.")

        pre_tail_safe_eos = bool(
            boundary_decision is not None
            and boundary_decision.pre_tail_safe_eos
            and (has_attention_evidence or not draft_out.draft_token_ids)
        )
        semantic_audit = {}
        semantic_step3_ids = draft_out.draft_token_ids
        if semantic_policy:
            decision_start = time.perf_counter()
            _, unfinished, activity = probe_channels if probe_channels is not None else ([], [], [])
            peaks = [x.frame_idx for x in boundary_info.candidates] if boundary_info else []
            acoustic_selection = adaptive
            if acoustic_selection is None:
                acoustic_selection = acoustic_plan(boundary_info, S) if boundary_info else {
                    "planned": 0, "fallback": False}
            acoustic_frames = int(acoustic_selection["planned"])
            maps = [AudioColumnMap(
                column_start=int(m["column_start"]), column_end=int(m["column_end"]),
                source_start_frame=m.get("source_start_frame"),
                source_end_frame=m.get("source_end_frame"),
                turn_index=int(m.get("turn_index", -1)), version=int(m.get("version", -1)),
            ) for m in draft_out.audio_column_map]
            parts = _decoded_parts(model.tokenizer, draft_out.draft_token_ids)
            readback = (draft_out.draft_to_audio_readback.detach().float().cpu().numpy()
                        if draft_out.draft_to_audio_readback is not None else None)
            per_head = (draft_out.per_head_readback.detach().float().cpu().numpy()
                        if draft_out.per_head_readback is not None else None)
            semantic_audit = coordinate_semantic_turn(
                coverage_state, policy=policy, turn_index=turn_idx,
                source_start=source_frame_start, old_end=cursor//spf, activity=activity,
                unfinished=unfinished, onsets=peaks, acoustic_frames=acoustic_frames,
                draft_ids=draft_out.draft_token_ids, probabilities=draft_out.draft_token_probs,
                parts=parts, readback=readback, per_head=per_head, maps=maps,
                stop_reason=draft_out.stop_reason.value, first_step_stop_prob=first_step_stop_prob,
                acoustic_fallback=bool(acoustic_selection["fallback"]),
                final=is_final_turn, abstain=observer_abstain, empty_policy=empty_policy,
                tau_commit=tau_commit, tau_hes=tau_hes, flush_frames=clause_flush_silence_frames)
            if tail_guard is not None and not is_final_turn:
                restrict_tail(semantic_audit, coverage_state, acoustic=acoustic_frames,
                              end=source_frame_start + S, limit=extra_limit,
                              protect_only=tail_guard == "revoked")
            semantic_step3_ids = semantic_audit["accepted_prefix"]
            semantic_audit.update(actual_resubmitted_old_frames=actual_resubmitted_old_frames,
                                  sampling_temperature=sampling_temperature,
                                  audio_column_map=draft_out.audio_column_map,
                                  decision_ms=1000*(time.perf_counter()-decision_start))
            selection = semantic_audit["selection"]
            pre_tail_safe_eos = bool(acoustic_frames and not observer_abstain and not is_final_turn
                                     and draft_out.stop_reason.value == "eos"
                                     and not semantic_audit["truncated_suffix"]
                                     and policy in ROLLBACK_POLICIES)

        if is_final_turn:
            accepted_ids = semantic_step3_ids if semantic_policy else draft_out.draft_token_ids
            planned_retain_frames = 0
            external_rule_truncated = False
            clause_pause_flushed = False
            pre_tail_safe_eos = False
            consumed_frontier = S
        elif independent:
            if online:
                if not pre_decode:
                    selection = adaptive or dict(acoustic_plan(boundary_info, S), trigger=probe_trigger)
            else:
                if not pre_decode:
                    reference = reference_cut(word_intervals, next_cursor)
                    required = reference['required'] or 0
                    selection = dict(raw_frames=required, planned=min(required, CAP, S),
                                     fallback=not word_intervals, reason=mfa_error,
                                     insufficient=required > min(CAP, S))
            planned_retain_frames = selection['planned']
            accepted_ids = draft_out.draft_token_ids
            external_rule_truncated = clause_pause_flushed = False
            consumed_frontier = S - planned_retain_frames
        elif policy == "no_retain":
            accepted_count = (
                boundary_decision.accepted_token_count
                if boundary_decision is not None
                else len(draft_out.draft_token_ids)
            )
            accepted_ids = draft_out.draft_token_ids[:accepted_count]
            planned_retain_frames = 0
            external_rule_truncated = bool(
                boundary_decision and boundary_decision.external_rule_truncated
            )
            clause_pause_flushed = False
            consumed_frontier = S
        elif policy in {"fixed_holdback", "repeated_input"}:
            assert fixed_ctrl is not None
            accepted_count = (
                boundary_decision.accepted_token_count
                if boundary_decision is not None
                else len(draft_out.draft_token_ids)
            )
            accepted_ids = draft_out.draft_token_ids[:accepted_count]
            requested_fixed = (fixed_ctrl.next_holdback_frames(current_total_frames=S, is_final=False)
                               if fixed_quotas is None else min(S if open_empty else max(0, S - 1), fixed_quotas[turn_idx]))
            planned_retain_frames = min(max_retain_frames, requested_fixed)
            external_rule_truncated = bool(
                boundary_decision and boundary_decision.external_rule_truncated
            )
            clause_pause_flushed = False
            consumed_frontier = max(0, S - planned_retain_frames)
        elif policy in SEMANTIC_POLICIES:
            accepted_ids = list(semantic_step3_ids)
            planned_retain_frames = semantic_audit["R_frames"]
            external_rule_truncated = bool(semantic_audit["truncated_suffix"])
            clause_pause_flushed = semantic_audit["clause_pause_flushed"]
            consumed_frontier = max(0, S-planned_retain_frames)
        elif policy == "selective_retain":
            if boundary_decision is None:
                raise RuntimeError("`selective_retain` requires per-turn boundary evidence.")
            commit_plan = plan_coordinated_commit_and_retention(
                speech_embeds=adapted_embeds,
                draft_token_ids=draft_out.draft_token_ids,
                accepted_token_count=boundary_decision.accepted_token_count,
                retain_audio_frames=boundary_decision.retain_audio_frames,
                current_num_samples=cur_samples,
                samples_per_frame=spf,
                is_final=False,
            )
            accepted_ids = (
                commit_plan.committed_token_ids[0].tolist()
                if commit_plan.committed_token_ids.numel() > 0
                else []
            )
            planned_retain_frames = int(commit_plan.actual_resubmitted_frames)
            external_rule_truncated = boundary_decision.external_rule_truncated
            clause_pause_flushed = boundary_decision.clause_pause_flushed
            consumed_frontier = boundary_decision.consumed_audio_frontier
        else:
            raise ValueError(f"Unknown policy: {policy}")

        policy_retain = int(planned_retain_frames)
        skip_kv = defer_empty and not accepted_ids
        deferred = skip_kv and not is_final_turn
        if deferred:
            # Defer the entire *uncommitted* span once, including any previous tail.
            # This is a storage decision, not an acoustic/semantic tail extension.
            planned_retain_frames = S
            consumed_frontier = 0
            clause_pause_flushed = pre_tail_safe_eos = False
        if fixed_ctrl is not None and fixed_quotas is None and not is_final_turn:
            # The controller charged its uncapped proposal. Reconcile once,
            # after both the normal cap and any full empty-turn deferral.
            fixed_ctrl.reconcile_actual_override(requested_fixed, planned_retain_frames)
        if skip_kv and semantic_audit:
            semantic_audit.update(policy_retain_frames=policy_retain, R_frames=planned_retain_frames,
                                  keep_audio_frames=0, clause_pause_flushed=False,
                                  deferred_empty_frames=S if deferred else 0)
        keep_audio_frames = (
            S if policy in {"repeated_input", "repeated_input_c2"} else max(0, S - planned_retain_frames)
        )
        if skip_kv:
            keep_audio_frames = 0
            # No user/assistant delimiters, KV writes or cache pruning. Readback
            # source versions still use the physical turn index.
            if hasattr(state, "turn_index"):
                state.turn_index += 1
        else:
            model.commit_turn(
                state=state,
                adapted_speech_embeds=adapted_embeds,
                accepted_token_ids=accepted_ids,
                keep_audio_frames=keep_audio_frames,
                audio_source_start_sample=source_start_sample,
                samples_per_frame=spf,
                max_kv_len=max_kv_len,
                physical_final=is_final_turn,
                **(dict(open_empty=True, max_open_empty_turns=max_open_empty_turns) if open_empty else {}),
                **({"is_final_turn": speech_ended} if getattr(model, "explicit_end_of_speech", False) else {}),
            )

        synchronize_device(model.device)
        turn_compute_ms = 1000.0 * (time.perf_counter() - t0)
        ca_time_ms = max(prev_ca_finish_ms, chunk_end_ms) + turn_compute_ms
        prev_ca_finish_ms = ca_time_ms

        accepted_text = model.tokenizer.decode(accepted_ids, skip_special_tokens=True)
        wait_audit = {}
        if debt is not None:
            wait_audit.update(unique_active_backlog=debt.active, recovery_eligible=offer_body,
                              recovery_body_mass=draft_out.recovery_body_mass,
                              initial_stop_overridden=draft_out.initial_stop_overridden)
            debt.committed(accepted_text)
        if empty_wait_turns:
            wait_audit = dict(empty_wait_turns=empty_wait_turns, empty_streak_before=empty_streak,
                              recent_active_frames=active_frames, recovery_enabled=recover,
                              initial_stop_overridden=bool(getattr(draft_out, "initial_stop_overridden", False)))
            wait_audit.update(recovery_stop_ceiling=recovery_stop_ceiling,
                              recovery_candidate_floor=recovery_candidate_floor)
            empty_streak = 0 if any(c.isalnum() for c in accepted_text) else empty_streak + 1
        char_start = char_cursor
        if accepted_text:
            emitted_text_parts.append(accepted_text)
            char_cursor += len(accepted_text)
            units = _split_emission_units(accepted_text, tgt_lang)
            emitted_units.extend(units)
            emission_cu_ms.extend([chunk_end_ms] * len(units))
            emission_ca_ms.extend([ca_time_ms] * len(units))
        char_end = char_cursor

        last_active_f = boundary_info.last_active_speech_frame if boundary_info is not None else S
        draft_start_sample = int(received.get("raw_slice_start_sample", cursor - carried_samples))
        draft_end_sample = draft_start_sample + int(draft_embeds.shape[1]) * spf
        repeated_samples = (max(0, min(previous_draft_interval[1], draft_end_sample)
                               - max(draft_start_sample, previous_draft_interval[0]))
                           if previous_draft_interval is not None else 0)
        repeated_frames = repeated_samples // spf
        cut_in_unfinished = bool(boundary_info.cut_in_unfinished_word) if boundary_info is not None else False
        # v4.1 Long-Pause Unconsumed Word Audit flag:
        # Did a >=600ms trailing pause flush while >=4 frames (80ms) of active speech remained unconsumed?
        long_pause_unconsumed_flag = bool(
            clause_pause_flushed and (last_active_f - consumed_frontier >= 4)
        )

        turn_audits.append(
            {
                "utt_id": utt_id,
                "policy": policy,
                "turn_idx": turn_idx,
                "is_final_turn": is_final_turn,
                "end_of_speech_prompt": speech_ended and getattr(model, "explicit_end_of_speech", False),
                "chunk_start_ms": 1000.0 * (cursor / float(sr)),
                "chunk_end_ms": chunk_end_ms,
                "num_audio_frames_in_turn": S,
                "encoder_valid_frames": S,
                "llm_draft_frames": int(draft_embeds.shape[1]),
                "llm_draft_start_sample": draft_start_sample,
                "llm_draft_end_sample": draft_end_sample,
                "llm_repeated_frames": repeated_frames,
                "actual_resubmitted_old_frames": actual_resubmitted_old_frames,
                "planned_retain_frames": int(planned_retain_frames),
                "committed_audio_frames": int(keep_audio_frames),
                "keep_audio_frames": int(keep_audio_frames),
                "first_step_stop_prob": first_step_stop_prob,
                "sampling_temperature": sampling_temperature,
                "stop_reason": draft_out.stop_reason.value,
                "model_emitted_eos": draft_out.stop_reason.value == "eos",
                **(dict(open_empty=True, open_streak=state.open_streak,
                        turn_is_open=state.turn_is_open) if open_empty else {}),
                **commit_flags(draft_out.stop_reason.value, draft_out.draft_token_ids, accepted_ids),
                "R_frames": int(planned_retain_frames),
                **wait_audit,
                **(dict(defer_empty=True, policy_retain_frames=policy_retain,
                        deferred_empty_frames=S if deferred else 0,
                        drained_empty_frames=S if skip_kv and is_final_turn else 0) if defer_empty else {}),
                **acoustic_audit,
                "a_frames": semantic_audit.get("a_frames", acoustic_audit.get(
                    "adaptive_requested_frames", planned_retain_frames if online else 0)),
                "e_frames": semantic_audit.get("e_frames", 0),
                "pre_tail_safe_eos": bool(pre_tail_safe_eos),
                "external_rule_truncated": bool(external_rule_truncated),
                "clause_pause_flushed": bool(clause_pause_flushed),
                "long_pause_unconsumed_flag": long_pause_unconsumed_flag,
                "cut_in_unfinished_word": cut_in_unfinished,
                "last_active_speech_frame": int(last_active_f),
                "consumed_audio_frontier": int(consumed_frontier),
                "raw_draft_tokens": len(draft_out.draft_token_ids),
                "penultimate_closed_risk": semantic_audit.get("penultimate_closed_risk", False),
                "selection": selection,
                "raw_draft_ids": list(draft_out.draft_token_ids),
                "raw_draft": list(draft_out.draft_token_ids),
                "raw_draft_text": model.tokenizer.decode(
                    draft_out.draft_token_ids, skip_special_tokens=True),
                "accepted_ids": list(accepted_ids),
                "accepted_prefix": list(accepted_ids),
                "truncated_suffix": list(draft_out.draft_token_ids[len(accepted_ids):]),
                **({"coverage_state": semantic_audit} if semantic_policy else {}),
                **received,
                "source_verified": source_verified,
                "received_start_sample": source_start_sample,
                "new_start_sample": cursor,
                "end_sample": next_cursor,
                "accepted_tokens": len(accepted_ids),
                "accepted_text": accepted_text,
                "char_start": char_start,
                "char_end": char_end,
                "turn_compute_ms": round(turn_compute_ms, 2),
            }
        )

        carried_samples = min(cur_samples, int(planned_retain_frames) * spf)
        previous_draft_interval = (draft_start_sample, draft_end_sample)
        cursor = next_cursor
        turn_idx += 1
        if is_final_turn:
            break

    check_receipts(turn_audits, strict=strict_receipts, samples=total_samples, spf=spf, chunk=chunk_samples)
    full_prediction = "".join(emitted_text_parts).strip()
    omnisteval_instance = {
        "index": utt_id,
        "prediction": full_prediction,
        "delays": emission_cu_ms,
        "elapsed": emission_ca_ms,
        "source_length": 1000.0 * (total_samples / float(sr)),
        "units": emitted_units,
    }
    return omnisteval_instance, turn_audits


def run_stage1_dataset(
    model: WhisperQwenSTModel,
    records: Sequence[Dict[str, Any]],
    *,
    output_dir: Path,
    tgt_lang: str,
    policy: str,
    chunk_ms: int = 1000,
    max_new_tokens: int = 48,
    probe: Optional[WordCompletenessProbe] = None,
    observer: Optional[FastDOAObserver] = None,
    fixed_mean_frames: float = 15.0,
    max_retain_frames: int = 35,
    enable_external_tail_truncation: bool = False,
    max_kv_len: Optional[int] = None,
    streaming_prompt_mode: str = "standard",
    probe_trigger: float = 0.5,
    acoustic_detector: Optional[AcousticDetector] = None,
    open_empty: bool = False,
    max_open_empty_turns: int = 8,
    defer_empty: Optional[bool] = None,
    empty_wait_turns: Optional[int] = 0,
    wait_probe: Optional[WordCompletenessProbe] = None,
    recovery_stop_ceiling: float = 0.50,
    recovery_candidate_floor: float = 0.05,
    empty_policy: str = "E0",
    tau_commit: float = .5,
    tau_hes: Optional[float] = None,
    coverage_options: Optional[dict] = None,
    ddev_parameters_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    fixed_quotas_by_id: Optional[Dict[str, Sequence[int]]] = None,
    frozen_protocol_sha256: Optional[str] = None,
    fixed_schedule_sha256: Optional[str] = None,
    fixed_schedule_arm: Optional[str] = None,
    budget_control: Optional[str] = None,
    budget_seed: Optional[int] = None,
    cut_offset: int = 0,
    manifest_offset: int = 0,
    strict_receipts: bool = False,
    exploration_config_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Run a manifest with an explicit boolean natural_end on every record."""
    control = budget_control
    if any(type(n) is not int or n < 0 for n in (cut_offset, manifest_offset)):
        raise ValueError("Invalid manifest offset")
    if fixed_quotas_by_id is not None:
        if not fixed_schedule_arm or policy != "fixed_holdback":
            raise ValueError("Fixed schedules require a named source arm")
        if control is None and frozen_protocol_sha256 is None:
            raise ValueError("Declare budget_control for non-frozen schedules")
        control = control or "Replay@" + fixed_schedule_arm
        if control not in {"Replay@" + fixed_schedule_arm, "Uniform@clip", "Shuffle@clip"}:
            raise ValueError("Control and source arm disagree")
        if set(fixed_quotas_by_id) != {str(r.get("id") or r.get("utt_id") or "") for r in records}:
            raise ValueError("Fixed schedule does not cover manifest")
    elif control is not None and control not in {"Const-R", "FrozenGlobalFixed@dev"}:
        raise ValueError("Control requires source schedules")
    if control is not None and policy != "fixed_holdback":
        raise ValueError("Budget controls require fixed_holdback")
    if (control == "Shuffle@clip" and type(budget_seed) is not int
            or control != "Shuffle@clip" and budget_seed is not None):
        raise ValueError("Supply a seed only for Shuffle@clip")
    if budget_control is not None:
        if frozen_protocol_sha256 or ddev_parameters_by_id is not None or defer_empty:
            raise ValueError("Explicit budget experiments require an independent run")
        defer_empty = False
        strict_receipts = True
    if control and len({r.get("id") or r.get("utt_id") for r in records}) != len(records):
        raise ValueError("Duplicate manifest ID in budget control")
    budget_rows = []
    if open_empty:
        if defer_empty or frozen_protocol_sha256 or ddev_parameters_by_id is not None:
            raise ValueError("Open-Empty requires a separate unfrozen run without deferral")
        defer_empty = False
    defer_empty = _defer_empty_default(
        defer_empty, frozen=bool(frozen_protocol_sha256) or ddev_parameters_by_id is not None
        or fixed_quotas_by_id is not None)
    if defer_empty and (frozen_protocol_sha256 or ddev_parameters_by_id is not None
                        or fixed_quotas_by_id is not None):
        raise ValueError("Deferred audio requires a separate run from frozen and matched schedules")
    if acoustic_detector is not None and (frozen_protocol_sha256 or ddev_parameters_by_id is not None):
        raise ValueError("Adaptive experiments require a separate run from the frozen protocol")
    empty_wait_turns = _wait_limit(empty_wait_turns, defer_empty, acoustic_detector, probe, wait_probe)
    recovery_stop_ceiling, recovery_candidate_floor = _recovery_thresholds(
        recovery_stop_ceiling, recovery_candidate_floor)
    for idx, rec in enumerate(records):
        if type(rec.get("natural_end")) is not bool:
            raise ValueError(f"Record {idx} needs an explicit boolean natural_end")
    output_dir.mkdir(parents=True, exist_ok=True)
    omni_path = output_dir / "instances.omnisteval.jsonl"
    audit_path = output_dir / "turn_audit.jsonl"

    all_audits: List[Dict[str, Any]] = []
    omni_lines: List[str] = []
    audit_lines: List[str] = []

    for idx, rec in enumerate(records):
        utt_id = str(rec.get("id") or rec.get("utt_id") or f"utt_{idx:05d}")
        parameter_row = ddev_parameters_by_id[utt_id] if ddev_parameters_by_id is not None else None
        row_tau_commit = float(parameter_row["tau_commit"]) if parameter_row else tau_commit
        row_coverage_options = (dict(low=parameter_row["low"], high=parameter_row["high"])
                                if parameter_row else coverage_options)
        row_fixed_quotas = fixed_quotas_by_id[utt_id] if fixed_quotas_by_id is not None else None
        wav = load_wav_segment(
            rec["wav_path"],
            offset_sec=float(rec.get("offset_sec", 0.0)),
            duration_sec=rec.get("duration_sec"),
        )
        if control:
            chunk = max(model.samples_per_frame, int(round(model.sample_rate * chunk_ms / 1000)))
            cuts = max(0, (len(wav) - 1) // chunk)
            seed = budget_seed + manifest_offset + idx if budget_seed is not None else None
            row_fixed_quotas = control_schedule(control, cuts, cut_offset, mean=fixed_mean_frames,
                                                source=row_fixed_quotas, seed=seed)
            budget_rows.append(dict(utt_id=utt_id, manifest_index=manifest_offset + idx,
                                    cut_offset=cut_offset, cuts=cuts, seed=seed, planned=sum(row_fixed_quotas)))
            cut_offset += cuts
        inst, audits = stream_single_utterance(
            model=model,
            wav=wav,
            utt_id=utt_id,
            word_intervals=rec.get('word_intervals') if policy == 'mfa_word_holdback' else None,
            mfa_error=rec.get('mfa_error') if policy == 'mfa_word_holdback' else None,
            tgt_lang=tgt_lang,
            policy=policy,
            chunk_ms=chunk_ms,
            max_new_tokens=max_new_tokens,
            probe=probe,
            probe_trigger=probe_trigger, acoustic_detector=acoustic_detector,
            open_empty=open_empty, max_open_empty_turns=max_open_empty_turns,
            defer_empty=defer_empty,
            empty_wait_turns=empty_wait_turns, wait_probe=wait_probe,
            recovery_stop_ceiling=recovery_stop_ceiling,
            recovery_candidate_floor=recovery_candidate_floor,
            empty_policy=empty_policy, tau_commit=row_tau_commit, tau_hes=tau_hes,
            coverage_options=row_coverage_options,
            observer=observer,
            fixed_mean_frames=fixed_mean_frames,
            max_retain_frames=max_retain_frames,
            enable_external_tail_truncation=enable_external_tail_truncation,
            max_kv_len=max_kv_len,
            fixed_quotas=row_fixed_quotas,
            natural_end=rec["natural_end"], strict_receipts=strict_receipts,
        )
        if control:
            if [row["R_frames"] for row in audits] != row_fixed_quotas + [0]:
                raise ValueError("Control schedule mismatch")
            budget_rows[-1]["actual"] = sum(row["actual_resubmitted_old_frames"] for row in audits)
        if parameter_row is not None:
            planned = [r["R_frames"] for r in audits]
            actual = [r["actual_resubmitted_old_frames"] for r in audits]
            if (not planned or planned[-1] or actual != [0] + planned[:-1]
                    or len(wav) != rec["samples"] or len(audits) != (len(wav)-1)//CHUNK+1
                    or (row_fixed_quotas is not None and planned[:-1] != list(row_fixed_quotas))):
                raise ValueError("D_dev old-frame or sample grid mismatch")
        omni_lines.append(json.dumps(inst, ensure_ascii=False))
        for a in audits:
            all_audits.append(a)
            audit_lines.append(json.dumps(a, ensure_ascii=False))

    omni_path.write_text("\n".join(omni_lines) + ("\n" if omni_lines else ""), encoding="utf-8")
    audit_path.write_text("\n".join(audit_lines) + ("\n" if audit_lines else ""), encoding="utf-8")

    summary = summarize_stage1_run(
        records,
        all_audits,
        policy=policy,
        tgt_lang=tgt_lang,
        chunk_ms=chunk_ms,
        peak_mem_gb=peak_memory_gb(model.device),
        streaming_prompt_mode=streaming_prompt_mode,
        whisper_padding_mask=getattr(model, "whisper_padding_mask", False),
        whisper_left_context_ms=getattr(model, "whisper_left_context_ms", -1),
        whisper_do_normalize=getattr(model, "whisper_do_normalize", False),
    )
    if open_empty:
        summary.update(open_empty=True, max_open_empty_turns=max_open_empty_turns)
    if defer_empty:
        summary["defer_empty"] = True
        summary["empty_wait_turns"] = empty_wait_turns
    if empty_wait_turns:
        summary["recovery_stop_ceiling"] = recovery_stop_ceiling
        summary["recovery_candidate_floor"] = recovery_candidate_floor
    if acoustic_detector is not None:
        summary["acoustic_mode"] = acoustic_detector.mode
        summary["acoustic_parameters"] = PRESETS[acoustic_detector.mode]
        summary["acoustic_tree_sha256"] = acoustic_detector.digests
    if ddev_parameters_by_id is not None:
        if set(ddev_parameters_by_id) != {str(r.get("id") or r.get("utt_id") or "") for r in records}:
            raise ValueError("Frozen D_dev parameters do not cover the selected manifest shard")
        summary["frozen_protocol_sha256"] = frozen_protocol_sha256
        summary["ddev_calibration_folds"] = {
            str(k): sum(v["fold"] == k for v in ddev_parameters_by_id.values()) for k in range(5)
        }
        summary["ddev_parameter_receipts"] = {
            key: {name: value[name] for name in
                  ("fold", "low", "high", "tau_commit", "fit_talks_sha256",
                   "uncalibrated_default_fallback")}
            for key, value in ddev_parameters_by_id.items()
        }
        summary["uncalibrated_default_fallback_count"] = sum(
            bool(v.get("uncalibrated_default_fallback", False)) for v in ddev_parameters_by_id.values())
    if exploration_config_bytes is not None:
        config_hash = sha256(exploration_config_bytes).hexdigest()
        summary["exploration_config_sha256"] = config_hash
        (output_dir / "exploration_config.json").write_bytes(exploration_config_bytes)
        (output_dir / "exploration_config.json.sha256").write_text(
            f"{config_hash}  exploration_config.json\n", encoding="utf-8")
    summary["source_verified"] = bool(all_audits) and all(t["source_verified"] for t in all_audits)
    if control:
        historical = budget_control is None and control.startswith("Replay@")
        summary.update(budget_control=control, budget_manifest=budget_rows, budget_seed=budget_seed,
                       fixed_schedule_name="Fixed@" + fixed_schedule_arm if historical else control,
                       fixed_schedule_arm=fixed_schedule_arm, fixed_schedule_sha256=fixed_schedule_sha256,
                       fixed_schedule_planned_old_frames=sum(t["planned"] for t in budget_rows))
        if control == "FrozenGlobalFixed@dev":
            summary["frozen_rate"] = [3170, 325]
        elif control == "Const-R":
            summary["constant_frames"] = int(fixed_mean_frames)
    elif policy == "fixed_holdback":
        summary["budget_control"] = "FixedBudgetHoldbackController"
        summary["fixed_mean_frames"] = fixed_mean_frames
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Stage 1 Controlled Streaming Runner.")
    parser.add_argument("--manifest-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--whisper-path", required=True)
    parser.add_argument("--qwen-path", required=True)
    parser.add_argument("--simulsense-dir", required=True)
    parser.add_argument("--tgt-lang", required=True, choices=["zh", "de", "ja", "fr", "es"])
    parser.add_argument(
        "--policy",
        required=True,
        choices=["no_retain", "repeated_input", "fixed_holdback", "selective_retain", "probe_only",
                 "mfa_word_holdback", "repeated_input_c2", "pre_decode_c2", "semantic_only",
                 "sync_holdback_no_trunc", "sync_rollback_full", "sync_rollback_v1",
                 "sync_rollback_v2", "sync_rollback_v3"],
    )
    parser.add_argument("--empty-policy", choices=["E0", "E1", "E2"], default="E0")
    parser.add_argument("--empty-wait-turns", type=int, default=0,
                        help="Reconsider greedy first-step EOS after N turns without words. "
                             "Use 0 for unbounded deferral. Default is 0 (off).")
    parser.add_argument("--recovery-stop-ceiling", type=float, default=0.50)
    parser.add_argument("--recovery-candidate-floor", type=float, default=0.05)
    parser.add_argument("--tau-commit", type=float, default=.5)
    parser.add_argument("--tau-hes", type=float)
    parser.add_argument("--frozen-protocol-json", default="")
    parser.add_argument("--protocol-sha256", default="")
    parser.add_argument("--strict-receipts", action="store_true")
    parser.add_argument("--fixed-schedules-json", default="")
    parser.add_argument("--fixed-schedules-sha256", default="")
    parser.add_argument("--fixed-schedule-arm", choices=["probe_only", "semantic_only",
                       "sync_holdback_no_trunc", "sync_rollback_full", "sync_rollback_v1",
                       "sync_rollback_v2", "sync_rollback_v3"], default="")
    parser.add_argument("--exploration-config-json", default="")
    parser.add_argument("--exploration-config-sha256", default="")
    parser.add_argument("--probe-trigger", type=float, default=0.5)
    parser.add_argument("--probe-ckpt", default="")
    parser.add_argument("--heads-json", default="")
    parser.add_argument("--acoustic-mode", choices=["legacy", *PRESETS],
                        help="New C2 acoustic arms default to balanced. Frozen protocols and controls stay legacy.")
    parser.add_argument("--acoustic-model-dir", type=Path)
    parser.add_argument("--chunk-ms", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--fixed-mean-frames", type=float, default=15.0)
    parser.add_argument(
        "--match-budget-from",
        default="",
        help="Path to selective_retain turn_audit.jsonl to auto-match actual LLM-input old frames!",
    )
    parser.add_argument("--max-retain-frames", type=int, default=35)
    parser.add_argument("--open-empty", action="store_true")
    parser.add_argument("--max-open-empty-turns", type=int, default=8)
    parser.add_argument("--defer-empty", action=argparse.BooleanOptionalAction, default=None,
                        help="Prepend all uncommitted audio after zero accepted tokens. "
                             "Default on for new unfrozen streaming runs.")
    truncation = parser.add_mutually_exclusive_group()
    truncation.add_argument("--disable-external-truncation", action="store_true")
    truncation.add_argument("--enable-external-truncation", action="store_true")
    parser.add_argument("--max-kv-len", type=int, default=0)
    parser.add_argument("--multiturn-adapter-dir", default="")
    parser.add_argument("--joint-sft-checkpoint", default="")
    parser.add_argument("--explicit-end-of-speech", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--streaming-prompt-mode",
        choices=["standard", "new_speech_only"],
        default="standard",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--whisper-padding-mask", action="store_true")
    parser.add_argument("--whisper-left-context-ms", type=int, default=-1)
    parser.add_argument("--whisper-do-normalize", action="store_true")
    args = parser.parse_args()
    try:
        acoustic_detector = configure_acoustics(args)
        if args.open_empty:
            if args.defer_empty or args.max_open_empty_turns != 8 or args.frozen_protocol_json:
                parser.error("Open-Empty requires limit 8 and a separate run without deferral")
            args.defer_empty = False
        args.defer_empty = _defer_empty_default(
            args.defer_empty, frozen=bool(args.frozen_protocol_json))
        _recovery_thresholds(args.recovery_stop_ceiling, args.recovery_candidate_floor)
        if args.defer_empty and args.frozen_protocol_json:
            parser.error("Deferred audio cannot change a frozen protocol")
        if args.empty_wait_turns and (args.empty_wait_turns < 0 or not args.defer_empty):
            parser.error("Positive --empty-wait-turns requires unfrozen deferred audio")
        wait_only_path = None
        if args.empty_wait_turns and acoustic_detector is None:
            path = Path(args.probe_ckpt) if args.probe_ckpt else (
                REPO_ROOT / "runs/en_zh_960ms_3track_20261214_r1/train_r1/npu_run/C2.pt")
            if sha256(path.read_bytes()).hexdigest() != C2_SHA256:
                parser.error("Empty-turn recovery requires the frozen C2 checkpoint")
            if not args.probe_ckpt:
                wait_only_path = path
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    if args.policy not in ROLLBACK_POLICIES:
        args.disable_external_truncation = not args.enable_external_truncation

    exploration_config_bytes = None
    if args.exploration_config_json or args.exploration_config_sha256:
        if not args.exploration_config_json or not args.exploration_config_sha256:
            parser.error("Exploration config requires both its path and SHA-256")
        exploration_config_bytes = Path(args.exploration_config_json).read_bytes()
        if sha256(exploration_config_bytes).hexdigest() != args.exploration_config_sha256:
            parser.error("Exploration config SHA-256 mismatch")
        exploration_config = json.loads(exploration_config_bytes)
        if exploration_config.get("policy") != args.policy:
            parser.error("Exploration config policy does not match this run")
    elif args.policy in VERSIONED_POLICIES:
        parser.error("Versioned rollback policies require a hashed exploration config")

    if args.joint_sft_checkpoint:
        sys.modules.setdefault("bitsandbytes", None)

    if args.num_shards <= 0 or not 0 <= args.shard_idx < args.num_shards:
        parser.error("require num-shards > 0 and 0 <= shard-idx < num-shards")

    records = [
        json.loads(ln)
        for ln in Path(args.manifest_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.max_samples > 0:
        records = records[: args.max_samples]

    ddev_parameters_by_id = fixed_quotas_by_id = None
    protocol_hash = schedule_hash = None
    if args.frozen_protocol_json:
        if not args.protocol_sha256:
            parser.error("--frozen-protocol-json requires --protocol-sha256")
        protocol_path = Path(args.frozen_protocol_json)
        payload = protocol_path.read_bytes()
        protocol_hash = sha256(payload).hexdigest()
        if protocol_hash != args.protocol_sha256:
            parser.error("Frozen protocol SHA-256 does not match --protocol-sha256")
        protocol = json.loads(payload)
        if args.policy in SEMANTIC_POLICIES and protocol["head_group"] != "Legacy-K6":
            parser.error("Frozen head group differs from K6. Keep historical snapshots separate.")
        pins = protocol["inputs"]
        if args.policy in VERSIONED_POLICIES:
            config_inputs = exploration_config.get("pinned_inputs", {})
            config_execution = exploration_config.get("execution", {})
            if (exploration_config.get("base_protocol_sha256") != protocol_hash
                    or config_inputs != {
                        "short_window_step500": pins["short_window_step500"],
                        "c2_weights": pins["c2_weights"],
                        "candidate_manifest": pins["candidate"],
                    }
                    or config_execution.get("chunk_ms") != args.chunk_ms
                    or config_execution.get("whisper_left_context_ms") != args.whisper_left_context_ms
                    or config_execution.get("whisper_do_normalize") != args.whisper_do_normalize
                    or config_execution.get("whisper_padding_mask") != args.whisper_padding_mask
                    or config_execution.get("streaming_prompt_mode") != args.streaming_prompt_mode
                    or config_execution.get("explicit_end_of_speech") != args.explicit_end_of_speech
                    or config_execution.get("empty_policy") != args.empty_policy
                    or config_execution.get("max_retain_frames") != args.max_retain_frames
                    or config_execution.get("max_new_tokens") != args.max_new_tokens
                    or config_execution.get("tgt_lang") != args.tgt_lang
                    or config_execution.get("head_group") != protocol["head_group"]
                    or config_execution.get("tau_commit") != .5
                    or any(row.get("tau_commit") != .5
                           for row in protocol["fold_calibration"].values())):
                parser.error("Exploration config does not match the frozen D_dev settings")
        if (sha256(Path(args.manifest_jsonl).read_bytes()).hexdigest() != pins["candidate"]
                or args.max_samples or args.match_budget_from or args.max_kv_len or args.heads_json
                or args.tgt_lang != "zh" or args.empty_policy != "E0" or args.chunk_ms != 960
                or args.max_retain_frames != 35 or args.probe_trigger != .5 or args.max_new_tokens != 48
                or args.whisper_left_context_ms != 15000 or args.whisper_padding_mask
                or not args.whisper_do_normalize or not args.explicit_end_of_speech
                or args.streaming_prompt_mode != "standard" or args.multiturn_adapter_dir
                or protocol["head_group"] not in ("Legacy-K6", "Legacy-K8") or protocol["empty_turn_policy"] != "E0"
                or protocol["chunk_frames"] != 48 or protocol["max_tail_frames"] != 35
                or args.policy not in SEMANTIC_POLICIES | {"no_retain", "fixed_holdback", "probe_only"}):
            parser.error("D_dev manifest or execution settings differ from the frozen protocol")
        ckpt = Path(args.joint_sft_checkpoint)/"checkpoint.json"
        if not ckpt.is_file() or sha256(ckpt.read_bytes()).hexdigest() != pins["short_window_step500"]:
            parser.error("Invalid short window checkpoint")
        if args.policy in SEMANTIC_POLICIES or args.policy == "probe_only":
            if not args.probe_ckpt or sha256(Path(args.probe_ckpt).read_bytes()).hexdigest() != pins["c2_weights"]:
                parser.error("Invalid C2 checkpoint")
        if args.policy in ROLLBACK_POLICIES and args.disable_external_truncation:
            parser.error("Full policy requires truncation")
        args.disable_external_truncation = args.policy not in ROLLBACK_POLICIES
        if (args.policy == "fixed_holdback") != bool(args.fixed_schedules_json):
            parser.error("Fixed@* requires a named measured schedule")
        fixed_schedule = None
        if args.fixed_schedules_json:
            if not args.fixed_schedule_arm:
                parser.error("--fixed-schedules-json requires --fixed-schedule-arm")
            schedule_path = Path(args.fixed_schedules_json)
            payload = schedule_path.read_bytes()
            schedule_hash = sha256(payload).hexdigest()
            if args.fixed_schedules_sha256 != schedule_hash:
                parser.error("Fixed schedule SHA-256 mismatch")
            fixed_schedule = json.loads(payload)
            if args.policy != "fixed_holdback":
                parser.error("Measured Fixed@* schedules require --policy fixed_holdback")
        elif args.fixed_schedule_arm or args.fixed_schedules_sha256:
            parser.error("--fixed-schedule-arm requires --fixed-schedules-json")
        try:
            ddev_parameters_by_id, fixed_quotas_by_id = resolve_ddev_run_config(
                records, protocol, fixed_schedule=fixed_schedule,
                fixed_schedule_arm=args.fixed_schedule_arm or None)
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid frozen D_dev run inputs: {exc}")
    elif args.protocol_sha256 or args.fixed_schedules_json or args.fixed_schedule_arm or args.fixed_schedules_sha256:
        parser.error("D_dev parameters and Fixed@* budgets require --frozen-protocol-json")
    elif args.policy in VERSIONED_POLICIES:
        parser.error("Versioned rollback policies require the frozen D_dev protocol")

    records = partition_records(records, args.shard_idx, args.num_shards)
    if ddev_parameters_by_id is not None:
        ids = {r["id"] for r in records}
        ddev_parameters_by_id = {k: ddev_parameters_by_id[k] for k in ids}
        if fixed_quotas_by_id is not None:
            fixed_quotas_by_id = {k: fixed_quotas_by_id[k] for k in ids}

    dev = resolve_device(args.device)
    model = WhisperQwenSTModel.from_simulsense_dir(
        whisper_path=args.whisper_path,
        qwen_path=args.qwen_path,
        simulsense_dir=args.simulsense_dir,
        device=dev,
        streaming_prompt_mode=args.streaming_prompt_mode,
        whisper_padding_mask=args.whisper_padding_mask,
        whisper_left_context_ms=args.whisper_left_context_ms,
        whisper_do_normalize=args.whisper_do_normalize,
        multiturn_adapter_dir=args.multiturn_adapter_dir or None,
        joint_sft_checkpoint=args.joint_sft_checkpoint or None,
        explicit_end_of_speech=args.explicit_end_of_speech,
    )

    probe = load_probe_checkpoint(args.probe_ckpt, dev) if args.probe_ckpt else None
    wait_probe = probe if wait_only_path is not None and probe is not None else (
        load_probe_checkpoint(wait_only_path, dev) if wait_only_path else None)
    heads = load_selected_heads(args.heads_json) if args.heads_json else None
    if heads is None and (args.policy in SEMANTIC_POLICIES or args.policy == "selective_retain"):
        heads = DEFAULT_READBACK_HEADS
    observer = FastDOAObserver(heads) if heads is not None else None

    fixed_mean = args.fixed_mean_frames
    if args.policy in {"fixed_holdback", "repeated_input"} and args.match_budget_from:
        fixed_mean = compute_actual_mean_resubmitted_frames(args.match_budget_from)
        logger.info(
            "Auto-matched fixed_holdback target budget to selective_retain actual LLM-input mean: %.2f frames",
            fixed_mean,
        )

    summary = run_stage1_dataset(
        model=model,
        records=records,
        output_dir=Path(args.output_dir),
        tgt_lang=args.tgt_lang,
        policy=args.policy,
        chunk_ms=args.chunk_ms,
        max_new_tokens=args.max_new_tokens,
        probe=probe,
        observer=observer,
        fixed_mean_frames=fixed_mean,
        probe_trigger=args.probe_trigger, acoustic_detector=acoustic_detector,
        open_empty=args.open_empty, max_open_empty_turns=args.max_open_empty_turns,
        defer_empty=args.defer_empty,
        empty_wait_turns=args.empty_wait_turns, wait_probe=wait_probe,
        recovery_stop_ceiling=args.recovery_stop_ceiling,
        recovery_candidate_floor=args.recovery_candidate_floor,
        empty_policy=args.empty_policy, tau_commit=args.tau_commit, tau_hes=args.tau_hes,
        max_retain_frames=args.max_retain_frames,
        enable_external_tail_truncation=not args.disable_external_truncation,
        max_kv_len=args.max_kv_len if args.max_kv_len > 0 else None,
        streaming_prompt_mode=args.streaming_prompt_mode,
        ddev_parameters_by_id=ddev_parameters_by_id,
        fixed_quotas_by_id=fixed_quotas_by_id,
        frozen_protocol_sha256=protocol_hash,
        fixed_schedule_sha256=schedule_hash,
        fixed_schedule_arm=args.fixed_schedule_arm or None, strict_receipts=args.strict_receipts,
        exploration_config_bytes=exploration_config_bytes,
    )
    if acoustic_detector is not None or args.empty_wait_turns:
        summary["c2_sha256"] = C2_SHA256
    summary["shard_idx"] = args.shard_idx
    summary["num_shards"] = args.num_shards
    summary["multiturn_adapter_dir"] = args.multiturn_adapter_dir or None
    summary["joint_sft_checkpoint"] = args.joint_sft_checkpoint or None
    summary["explicit_end_of_speech"] = args.explicit_end_of_speech
    summary["external_tail_truncation_enabled"] = not args.disable_external_truncation
    summary["max_new_tokens"] = args.max_new_tokens
    (Path(args.output_dir) / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

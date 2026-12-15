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

from proposed_modules.backbone_simulsense import WhisperQwenSTModel  # noqa: E402
from proposed_modules.coverage_state import AudioColumnMap, CandidateWordSpan, CoverageState  # noqa: E402
from proposed_modules.device_compat import (  # noqa: E402
    peak_memory_gb,
    resolve_device,
    synchronize_device,
)
from proposed_modules.fast_doa_observer import (  # noqa: E402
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

logger = logging.getLogger(__name__)


def load_probe_checkpoint(ckpt_path: str | Path, device: torch.device) -> WordCompletenessProbe:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = payload.get("config", {"encoder_dim": 1280, "hidden_dim": 256, "kernel_size": 3})
    probe = WordCompletenessProbe(**cfg)
    probe.load_state_dict(payload["state_dict"])
    return probe.to(device).eval()


def load_selected_heads(heads_json: str | Path) -> List[Tuple[int, int]]:
    data = json.loads(Path(heads_json).read_text(encoding="utf-8"))
    raw = data.get("selected_heads", data)
    return [(int(pair[0]), int(pair[1])) for pair in raw]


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


SEMANTIC_POLICIES = {"semantic_only", "sync_holdback_no_trunc", "sync_rollback_full"}


def _candidate_word_spans(activity, onset_frames, unfinished, source_start_frame):
    if len(activity) != len(unfinished):
        raise ValueError("C2 activity and unfinished channels differ in length")
    onset = set(map(int, onset_frames))
    active = np.asarray(activity, dtype=np.float32) >= 0.5
    edge = np.asarray(unfinished, dtype=np.float32)
    spans = []
    start = None
    for i, voiced in enumerate(active):
        if not voiced:
            if start is not None:
                spans.append(CandidateWordSpan(source_start_frame+start, source_start_frame+i))
                start = None
        elif start is None:
            start = i
        elif i in onset and min(float(edge[i-1]), float(edge[i])) < 0.5:
            spans.append(CandidateWordSpan(source_start_frame+start, source_start_frame+i))
            start = i
    if start is not None:
        spans.append(CandidateWordSpan(source_start_frame+start, source_start_frame+len(active),
                                       bool(float(edge[-1]) >= 0.5)))
    return spans


def _decoded_token_pieces(tokenizer, token_ids):
    pieces, previous = [], ""
    for end in range(1, len(token_ids)+1):
        try:
            current = tokenizer.decode(token_ids[:end], skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
        except TypeError:
            current = tokenizer.decode(token_ids[:end], skip_special_tokens=True)
        pieces.append(current[len(previous):] if current.startswith(previous) else "")
        previous = current
    return pieces


def _split_emission_units(text: str, tgt_lang: str) -> List[str]:
    if not text:
        return []
    if tgt_lang.lower() in {"zh", "ja", "ko"}:
        return [ch for ch in text if not ch.isspace()]
    return [tok for tok in text.strip().split() if tok]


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
    enable_external_tail_truncation: bool = True,
    max_kv_len: Optional[int] = None,
    clause_flush_silence_frames: int = 30,
    word_intervals: Optional[Sequence[Sequence[int]]] = None,
    mfa_error: Optional[str] = None,
    fixed_quotas: Optional[Sequence[int]] = None,
    probe_trigger: float = 0.5,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run one full streaming utterance/talk and return `(omnisteval_instance, turn_audit_rows)`."""
    sr = model.sample_rate
    spf = model.samples_per_frame  # 320 samples = 20 ms
    chunk_samples = max(spf, int(round(sr * (chunk_ms / 1000.0))))
    total_samples = len(wav)
    if fixed_quotas is not None:
        if (policy not in {"fixed_holdback", "repeated_input", "pre_decode_fixed"}
                or len(fixed_quotas) != max(0, (total_samples - 1) // chunk_samples)
                or any(not 0 <= n <= max_retain_frames for n in fixed_quotas)):
            raise ValueError("Invalid predetermined fixed quotas")
    pre_decode = policy in {"pre_decode_c2", "pre_decode_fixed", "pre_decode_mfa"}
    online = policy in {"probe_only", "repeated_input_c2", "pre_decode_c2"}
    if not 0 <= probe_trigger <= 1 or (not online and probe_trigger != 0.5):
        raise ValueError("Invalid probe trigger or policy")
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
            raise ValueError("sync_rollback_full requires draft truncation")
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
    coverage_state = CoverageState() if semantic_policy else None
    fixed_ctrl = (
        FixedBudgetHoldbackController(mean_retain_frames=fixed_mean_frames)
        if policy in {"fixed_holdback", "repeated_input", "pre_decode_fixed"}
        else None
    )

    carried_samples = 0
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
        new_samples = next_cursor - cursor

        # Exact LLM input span for this turn: `[cursor - carried_samples, next_cursor)`
        actual_resubmitted_old_frames = int(round(carried_samples / float(spf)))
        cur_samples = carried_samples + new_samples
        context_wav = wav[:next_cursor]
        chunk_end_ms = 1000.0 * (next_cursor / float(sr))

        synchronize_device(model.device)
        t0 = time.perf_counter()

        raw_whisper_states, adapted_embeds = model.encode_speech_with_raw_states(
            context_wav=context_wav,
            cur_samples=cur_samples,
        )
        S = int(adapted_embeds.shape[1])
        slice_info = getattr(model, "last_speech_slice", None)
        received = {}
        if slice_info and cur_samples:
            origin = slice_info["encoder_start_sample"]
            raw_start = origin + slice_info["raw_start_frame"] * spf
            if (S != int(raw_whisper_states.shape[1])
                    or S != slice_info["raw_end_frame"] - slice_info["raw_start_frame"]):
                raise ValueError("Raw and adapted speech lengths disagree")
            old = min(S, max(0, (cursor - raw_start) // spf))
            actual_resubmitted_old_frames = old
            received = dict(**slice_info, raw_slice_start_sample=raw_start, adapted_valid_frames=S,
                            llm_old_end_sample=raw_start + old * spf, carried_samples=carried_samples,
                            whisper_left_context=cursor - carried_samples - origin,
                            rounding_samples=raw_start + S * spf - next_cursor)

        # Run one shared acoustic boundary analysis for truncation and policy diagnostics.
        boundary_info = None
        selection = {}
        probe_channels = None
        if probe is not None and S > 0 and not (independent and is_final_turn):
            p_b, p_u, p_a = probe.predict_probs(raw_whisper_states)
            probe_channels = tuple(x[0].detach().float().cpu().numpy() for x in (p_b,p_u,p_a))
            boundary_info = extract_tail_boundary_candidates(
                p_b[0].cpu(),
                p_u[0].cpu(),
                p_a[0].cpu(),
                max_subword_holdback_frames=CAP,
                unfinished_cut_threshold=probe_trigger,
            )

        preplanned_retain_frames = 0
        draft_embeds = adapted_embeds
        if pre_decode and not is_final_turn:
            if policy == "pre_decode_c2":
                selection = dict(acoustic_plan(boundary_info, S), trigger=probe_trigger)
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
        draft_out = model.draft_turn(
            state=state, adapted_speech_embeds=draft_embeds,
            observer=observer if observe_draft else None,
            max_new_tokens=max_new_tokens, is_final_turn=is_final_turn,
            source_frame_start=source_frame_start,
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
        if not independent and not is_final_turn and boundary_info is not None:
            if effective_external_truncation and not has_attention_evidence:
                raise RuntimeError("Shared external tail truncation requires draft-to-audio attention.")
            attn_mat = (
                draft_out.draft_to_audio_attn
                if has_attention_evidence
                else torch.zeros((len(draft_out.draft_token_ids), S), dtype=torch.float32)
            )
            boundary_decision = coordinate_text_commit_and_tail_retention(
                draft_token_ids=draft_out.draft_token_ids,
                draft_token_probs=draft_out.draft_token_probs,
                draft_to_audio_attn=attn_mat,
                boundary_info=boundary_info,
                allow_external_draft_truncation=effective_external_truncation,
                stop_reason=draft_out.stop_reason,
                max_retain_audio_frames=max_retain_frames,
                clause_flush_silence_frames=clause_flush_silence_frames,
            )
        if effective_external_truncation and not is_final_turn and boundary_decision is None:
            raise RuntimeError("Shared external tail truncation requires per-turn boundary evidence.")

        pre_tail_safe_eos = bool(
            boundary_decision is not None
            and boundary_decision.pre_tail_safe_eos
            and (has_attention_evidence or not draft_out.draft_token_ids)
        )
        semantic_audit = {}
        semantic_step3_ids = draft_out.draft_token_ids
        semantic_budget = dict(a=0, e=0, total=0, interior_gap=[], reasons=[])
        if semantic_policy:
            history_snapshot = dict(
                cells=coverage_state.snapshot(),
                committed_text=list(coverage_state.committed_text),
                semantic_status=coverage_state.semantic_status,
            )
            prefix_length = (
                boundary_decision.accepted_token_count
                if policy == "sync_rollback_full" and boundary_decision is not None
                else len(draft_out.draft_token_ids)
            )
            semantic_step3_ids = list(draft_out.draft_token_ids[:prefix_length])
            if probe_channels is not None:
                onset, unfinished, activity = probe_channels
                candidates = _candidate_word_spans(
                    activity, [x.frame_idx for x in boundary_info.candidates],
                    unfinished, source_frame_start)
                acoustic_frames = int(acoustic_plan(boundary_info, S)["planned"])
            else:
                candidates, acoustic_frames = [], 0
            maps = [AudioColumnMap(
                column_start=int(m["column_start"]), column_end=int(m["column_end"]),
                source_start_frame=m.get("source_start_frame"),
                source_end_frame=m.get("source_end_frame"),
                turn_index=int(m.get("turn_index", -1)), version=int(m.get("version", -1)),
            ) for m in draft_out.audio_column_map]
            token_texts = _decoded_token_pieces(model.tokenizer, draft_out.draft_token_ids)
            readback = (draft_out.draft_to_audio_readback.detach().float().cpu().numpy()
                        if draft_out.draft_to_audio_readback is not None else None)
            per_head = (draft_out.per_head_readback.detach().float().cpu().numpy()
                        if draft_out.per_head_readback is not None else None)
            reencoded = []
            old_end_frame = cursor // spf
            if old_end_frame > source_frame_start:
                reencoded.append((source_frame_start,old_end_frame))
            update = coverage_state.update_from_readback(
                turn_index=turn_idx, draft_token_ids=draft_out.draft_token_ids,
                accepted_token_ids=semantic_step3_ids, token_texts=token_texts,
                readback=readback, per_head_readback=per_head, column_maps=maps,
                candidates=candidates, reencoded_intervals=reencoded,
                observer_abstain=observer_abstain,
            )
            total, interior_gap = coverage_state.suggested_tail(
                next_cursor//spf,max_frames=max_retain_frames)
            a_frames = min(acoustic_frames,max_retain_frames,S)
            if policy == "semantic_only":
                a_frames=0
                e_frames=min(total,max_retain_frames,S)
            else:
                e_frames=min(max(0,total-a_frames),max_retain_frames-a_frames,S-a_frames)
            reasons=[]
            if observer_abstain: reasons.append("observer_abstain")
            if policy == "semantic_only": reasons.append("c2_guard_disabled")
            elif a_frames: reasons.append("c2_half_word_guard")
            if e_frames: reasons.append("uncovered_or_open_tail_suffix")
            elif not candidates: reasons.append("no_candidate_suffix")
            if interior_gap: reasons.append("interior_gap_not_recalled")
            if total>a_frames+e_frames: reasons.append("combined_frame_or_input_limit")
            if is_final_turn:
                a_frames=e_frames=total=0
                reasons.append("final_turn_forces_zero")
            semantic_budget=dict(a=a_frames,e=e_frames,total=a_frames+e_frames,
                                 suggested_total=total,interior_gap=interior_gap,reasons=reasons)
            selection=dict(semantic_budget)
            semantic_audit=dict(
                raw_draft=list(draft_out.draft_token_ids),
                accepted_prefix=list(semantic_step3_ids),
                truncated_suffix=list(draft_out.draft_token_ids[prefix_length:]),
                a_frames=a_frames,e_frames=e_frames,R_frames=a_frames+e_frames,
                keep_audio_frames=max(0,S-a_frames-e_frames),
                actual_resubmitted_old_frames=actual_resubmitted_old_frames,
                first_step_stop_prob=first_step_stop_prob,
                sampling_temperature=sampling_temperature,
                history_snapshot=history_snapshot,coverage_update=update,
                interior_gap=interior_gap,semantic_status="UNKNOWN",
                coverage_state=dict(cells=coverage_state.snapshot(),
                                    committed_text=list(coverage_state.committed_text),
                                    semantic_status="UNKNOWN"),
            )

        if is_final_turn:
            accepted_ids = semantic_step3_ids if semantic_policy else draft_out.draft_token_ids
            planned_retain_frames = 0
            external_rule_truncated = False
            clause_pause_flushed = False
            immediate_eos_wait = (
                draft_out.stop_reason.value == "eos" and len(draft_out.draft_token_ids) == 0
            )
            pre_tail_safe_eos = False
            consumed_frontier = S
        elif independent:
            if online:
                if not pre_decode:
                    selection = dict(acoustic_plan(boundary_info, S), trigger=probe_trigger)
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
            immediate_eos_wait = draft_out.stop_reason.value == 'eos' and not accepted_ids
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
            immediate_eos_wait = (
                draft_out.stop_reason.value == "eos" and len(draft_out.draft_token_ids) == 0
            )
            consumed_frontier = S
        elif policy in {"fixed_holdback", "repeated_input"}:
            assert fixed_ctrl is not None
            accepted_count = (
                boundary_decision.accepted_token_count
                if boundary_decision is not None
                else len(draft_out.draft_token_ids)
            )
            accepted_ids = draft_out.draft_token_ids[:accepted_count]
            planned_retain_frames = min(
                max_retain_frames,
                fixed_ctrl.next_holdback_frames(current_total_frames=S, is_final=False)
                if fixed_quotas is None else min(S, fixed_quotas[turn_idx]),
            )
            external_rule_truncated = bool(
                boundary_decision and boundary_decision.external_rule_truncated
            )
            clause_pause_flushed = False
            immediate_eos_wait = (
                draft_out.stop_reason.value == "eos" and len(draft_out.draft_token_ids) == 0
            )
            consumed_frontier = max(0, S - planned_retain_frames)
        elif policy in SEMANTIC_POLICIES:
            accepted_ids=list(semantic_step3_ids)
            planned_retain_frames=int(semantic_budget["total"])
            external_rule_truncated=bool(boundary_decision and boundary_decision.external_rule_truncated)
            clause_pause_flushed=bool(boundary_decision and boundary_decision.clause_pause_flushed)
            immediate_eos_wait=(draft_out.stop_reason.value == "eos" and not accepted_ids)
            consumed_frontier=max(0,S-planned_retain_frames)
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
            immediate_eos_wait = boundary_decision.immediate_eos_wait
            consumed_frontier = boundary_decision.consumed_audio_frontier
        else:
            raise ValueError(f"Unknown policy: {policy}")

        keep_audio_frames = (
            S if policy in {"repeated_input", "repeated_input_c2"} else max(0, S - planned_retain_frames)
        )
        model.commit_turn(
            state=state,
            adapted_speech_embeds=adapted_embeds,
            accepted_token_ids=accepted_ids,
            keep_audio_frames=keep_audio_frames,
            audio_source_start_sample=source_start_sample,
            samples_per_frame=spf,
            max_kv_len=max_kv_len,
            **({"is_final_turn": is_final_turn} if getattr(model, "explicit_end_of_speech", False) else {}),
        )

        synchronize_device(model.device)
        turn_compute_ms = 1000.0 * (time.perf_counter() - t0)
        ca_time_ms = max(prev_ca_finish_ms, chunk_end_ms) + turn_compute_ms
        prev_ca_finish_ms = ca_time_ms

        accepted_text = model.tokenizer.decode(accepted_ids, skip_special_tokens=True)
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
                "end_of_speech_prompt": is_final_turn and getattr(model, "explicit_end_of_speech", False),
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
                "immediate_eos_wait": bool(immediate_eos_wait),
                "pre_tail_safe_eos": bool(pre_tail_safe_eos),
                "external_rule_truncated": bool(external_rule_truncated),
                "clause_pause_flushed": bool(clause_pause_flushed),
                "long_pause_unconsumed_flag": long_pause_unconsumed_flag,
                "cut_in_unfinished_word": cut_in_unfinished,
                "last_active_speech_frame": int(last_active_f),
                "consumed_audio_frontier": int(consumed_frontier),
                "raw_draft_tokens": len(draft_out.draft_token_ids),
                "selection": selection,
                "raw_draft_ids": list(draft_out.draft_token_ids),
                "raw_draft": list(draft_out.draft_token_ids),
                "accepted_ids": list(accepted_ids),
                "accepted_prefix": list(accepted_ids),
                "truncated_suffix": list(draft_out.draft_token_ids[len(accepted_ids):]),
                **({"coverage_state": semantic_audit} if semantic_policy else {}),
                **received,
                "received_start_sample": cursor - carried_samples,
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
    enable_external_tail_truncation: bool = True,
    max_kv_len: Optional[int] = None,
    streaming_prompt_mode: str = "standard",
    probe_trigger: float = 0.5,
) -> Dict[str, Any]:
    """Run one full policy over a manifest and write all logs to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    omni_path = output_dir / "instances.omnisteval.jsonl"
    audit_path = output_dir / "turn_audit.jsonl"

    all_audits: List[Dict[str, Any]] = []
    omni_lines: List[str] = []
    audit_lines: List[str] = []

    for idx, rec in enumerate(records):
        utt_id = str(rec.get("id") or rec.get("utt_id") or f"utt_{idx:05d}")
        wav = load_wav_segment(
            rec["wav_path"],
            offset_sec=float(rec.get("offset_sec", 0.0)),
            duration_sec=rec.get("duration_sec"),
        )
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
            probe_trigger=probe_trigger,
            observer=observer,
            fixed_mean_frames=fixed_mean_frames,
            max_retain_frames=max_retain_frames,
            enable_external_tail_truncation=enable_external_tail_truncation,
            max_kv_len=max_kv_len,
        )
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
                 "mfa_word_holdback", "repeated_input_c2", "semantic_only",
                 "sync_holdback_no_trunc", "sync_rollback_full"],
    )
    parser.add_argument("--probe-trigger", type=float, default=0.5)
    parser.add_argument("--probe-ckpt", default="")
    parser.add_argument("--heads-json", default="")
    parser.add_argument("--chunk-ms", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--fixed-mean-frames", type=float, default=15.0)
    parser.add_argument(
        "--match-budget-from",
        default="",
        help="Path to selective_retain turn_audit.jsonl to auto-match actual LLM-input old frames!",
    )
    parser.add_argument("--max-retain-frames", type=int, default=35)
    parser.add_argument("--disable-external-truncation", action="store_true")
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

    if args.joint_sft_checkpoint:
        sys.modules.setdefault("bitsandbytes", None)

    if args.num_shards <= 0 or not 0 <= args.shard_idx < args.num_shards:
        parser.error("require num-shards > 0 and 0 <= shard-idx < num-shards")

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
    observer = (
        FastDOAObserver(load_selected_heads(args.heads_json))
        if args.heads_json
        else None
    )

    fixed_mean = args.fixed_mean_frames
    if args.policy in {"fixed_holdback", "repeated_input"} and args.match_budget_from:
        fixed_mean = compute_actual_mean_resubmitted_frames(args.match_budget_from)
        logger.info(
            "Auto-matched fixed_holdback target budget to selective_retain actual LLM-input mean: %.2f frames",
            fixed_mean,
        )

    records = [
        json.loads(ln)
        for ln in Path(args.manifest_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.max_samples > 0:
        records = records[: args.max_samples]
    records = partition_records(records, args.shard_idx, args.num_shards)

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
        probe_trigger=args.probe_trigger,
        max_retain_frames=args.max_retain_frames,
        enable_external_tail_truncation=not args.disable_external_truncation,
        max_kv_len=args.max_kv_len if args.max_kv_len > 0 else None,
        streaming_prompt_mode=args.streaming_prompt_mode,
    )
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

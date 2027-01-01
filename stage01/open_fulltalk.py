"""Continuous En→Zh inference with a bounded, whole-dialogue Raw-KV window.

The window runs after commit, independently of the legacy audio-only pruning
option. A physical block inside an open dialogue has no user header. Such a
block is never a legal left boundary. Stored keys are unrotated. Qwen applies
RoPE over the compacted positions on the next forward pass.
"""
from dataclasses import replace

from proposed_modules.sync_rollback_processor import slice_raw_dynamic_cache
from stage01.run_stage1_streaming import stream_single_utterance

HIGH = 8192
LOW = 6144


def _keep_body(state, low, length, body_turns):
    """Drop complete empty groups first and always retain the most recent group."""
    groups = []
    for span in state.turn_spans:
        if span.audio_span[0] > span.turn_start:
            groups.append([])
        if not groups:
            raise ValueError("Headerless first group")
        groups[-1].append(span)
    cursor = state.system_cache_len
    for span in state.turn_spans:
        if span.turn_start != cursor:
            raise ValueError("Discontinuous group")
        cursor = span.text_span[1]
    if cursor != length:
        raise ValueError("Incomplete group")

    def has_body(i):
        return any(s.source_turn_index in body_turns for s in groups[i])

    drop = set()
    remaining = length
    for i in sorted(range(len(groups) - 1), key=has_body):
        if remaining <= low:
            break
        group = groups[i]
        remaining -= group[-1].text_span[1] - group[0].turn_start
        drop.add(i)
    if remaining > low:
        raise ValueError("Newest dialogue exceeds window")
    cursor = state.system_cache_len
    ranges = [(0, cursor)]
    kept = []
    for i, group in enumerate(groups):
        if i in drop:
            continue
        ranges.append((group[0].turn_start, group[-1].text_span[1]))
        for span in group:
            delta = span.turn_start - cursor
            kept.append(replace(span, turn_start=cursor,
                                audio_span=tuple(x - delta for x in span.audio_span),
                                text_span=tuple(x - delta for x in span.text_span)))
            cursor = kept[-1].text_span[1]
    cache = slice_raw_dynamic_cache(state.past_key_values, ranges)
    if int(cache.get_seq_length()) != remaining or cursor != remaining:
        raise ValueError("Incorrect anchored span mapping")
    state.past_key_values, state.turn_spans = cache, kept
    return length - remaining


def compact(state, high: int = HIGH, low: int = LOW, *, body_turns=None) -> int:
    """Return the number of removed positions, preserving the system prompt."""
    length = int(state.past_key_values.get_seq_length())
    if length <= high or state.turn_is_open:
        return 0
    system = state.system_cache_len
    if not system < low < high:
        raise ValueError("Invalid Raw-KV window")
    if body_turns is not None:
        return _keep_body(state, low, length, body_turns)
    spans = state.turn_spans
    # The header has nonzero length even when keep_f is zero. For a continuation
    # audio starts exactly at turn_start. Count only complete user groups.
    idx = next((i for i, span in enumerate(spans)
                if span.audio_span[0] > span.turn_start
                and length - span.turn_start + system <= low), None)
    if not idx or spans[idx - 1].text_span[1] != spans[idx].turn_start:
        raise ValueError("No complete suffix fits the Raw-KV window")
    start = spans[idx].turn_start
    delta = start - system
    if delta <= 0:
        raise ValueError("Invalid dialogue boundary")
    cache = slice_raw_dynamic_cache(state.past_key_values, [(0, system), (start, length)])
    if int(cache.get_seq_length()) != length - delta:
        raise ValueError("Incorrect compacted Raw-KV length")

    def shift(pair):
        return pair[0] - delta, pair[1] - delta

    kept = [replace(span, turn_start=span.turn_start - delta,
                    audio_span=shift(span.audio_span), text_span=shift(span.text_span))
            for span in spans[idx:]]
    if kept[0].turn_start != system or kept[-1].text_span[1] != length - delta:
        raise ValueError("Incorrect compacted span mapping")
    state.turn_spans = kept
    state.past_key_values = cache
    return delta


class FullTalkStream:
    """Delegate the standard streaming API and record (KV length, evictions)."""

    def __init__(self, model, *, preserve_body=False):
        self.body_turns = set() if preserve_body else None
        self.model = model
        self.events = []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def commit_turn(self, **kwargs):
        if kwargs.get("max_kv_len"):
            raise ValueError("Do not combine whole-dialogue and legacy pruning")
        state = kwargs["state"]
        if self.body_turns is not None:
            text = self.model.tokenizer.decode(kwargs["accepted_token_ids"], skip_special_tokens=True)
            if any(c.isalnum() for c in text):
                self.body_turns.add(state.turn_index)
        self.model.commit_turn(**kwargs)
        removed = 0
        if not (kwargs.get("physical_final") or kwargs.get("is_final_turn")):
            removed = compact(state) if self.body_turns is None else compact(state, body_turns=self.body_turns)
            if removed and self.body_turns is not None:
                self.body_turns.intersection_update(t.source_turn_index for t in state.turn_spans)
        length = int(state.past_key_values.get_seq_length())
        self.events.append((length, removed))
        if length >= HIGH + 2048:
            raise ValueError("Unexpected Raw-KV growth")


def run_fulltalk(model, wav, *, utt_id: str, open_empty: bool, probe=None, detector=None,
                 preserve_body=False, body_recovery=None, natural_end=True):
    """One complete recording, with either zero retention or a balanced C2 pair.

    Use the joint SFT protocol (including the explicit physical-end prompt).
    The caller loads and verifies weights and supplies mono 16 kHz samples.
    """
    if not model.explicit_end_of_speech or model.sample_rate != 16000:
        raise ValueError("Expected explicit utterance end and 16 kHz audio")
    if (probe is None) != (detector is None) or (detector and detector.mode != "balanced"):
        raise ValueError("Supply both the frozen probe and balanced detector, or neither")
    stream = FullTalkStream(model, preserve_body=preserve_body)
    instance, turns = stream_single_utterance(
        stream, wav, utt_id=utt_id, tgt_lang="zh", chunk_ms=960, max_new_tokens=48,
        policy="probe_only" if detector is not None else "no_retain",
        probe=probe, acoustic_detector=detector, natural_end=natural_end, defer_empty=False,
        body_recovery=body_recovery, strict_receipts=True,
        open_empty=open_empty, max_open_empty_turns=8, max_retain_frames=35,
    )
    if len(turns) != len(stream.events) or not turns or turns[-1]["R_frames"]:
        raise ValueError("Incomplete stream")
    previous = 0
    for turn in turns:
        requested = turn["adaptive_requested_frames"] if detector is not None else 0
        if (turn["actual_resubmitted_old_frames"] != previous or turn["R_frames"] != requested
                or turn["committed_audio_frames"] + requested != turn["llm_draft_frames"]
                or turn["truncated_suffix"] or turn["external_rule_truncated"]):
            raise ValueError("Retention or draft accounting mismatch")
        previous = requested
    return instance, turns, stream.events

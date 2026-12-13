"""Paired nonfinal recovery when the next source sentence has already begun."""

from __future__ import annotations

from hashlib import sha256
import wave

import numpy as np

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from stage01.recovery_sft_objective import CHUNK, DECODE_CAP
from stage01.train_multiturn_sft import TurnTargets


def load_onset_pair(
    row: dict, model: WhisperQwenSTModel,
) -> tuple[np.ndarray, TurnTargets, TurnTargets]:
    """Keep the current original target in both branches and add only the missing span."""
    index, origin, cutoff = (row[key] for key in ("current_turn_index", "start_sample", "cutoff_samples"))
    if (type(index) is not int or index < 1 or type(origin) is not int or origin < 0 or type(cutoff) is not int
            or cutoff != (index + 1) * CHUNK or row["natural_end"] is not False):
        raise ValueError("Expected an exact, nonfinal 960 ms onset prefix")
    left, right = origin + index * CHUNK, origin + cutoff
    history, current, missed = (row[key] for key in ("complete_history", "complete_target_zh", "recovery_span_zh"))
    if (not isinstance(history, list) or len(history) != index or any(not isinstance(text, str) for text in history)
            or not isinstance(current, str) or not isinstance(missed, str) or not missed.strip()
            or history[-1] != missed or row["withheld_history"] != history[:-1] + [""]
            or row["withheld_target_zh"] != missed + current):
        raise ValueError("The onset pair must preserve the current target and recover exactly the missing span")
    if not left - CHUNK <= row["closed_end_abs"] <= left <= row["next_start_abs"] < right:
        raise ValueError("Source sentence boundaries drifted")
    anchors = row["new_source_anchors"]
    if not anchors or any(anchor["sentence_id"] != row["next_id"] or not max(left, row["next_start_abs"]) < anchor["end_abs"] <= right
                          for anchor in anchors):
        raise ValueError("The prefix does not support the next sentence's completed source words")
    last_target = row["new_target_last_anchor_abs"]
    if (current and (last_target is None or not row["next_start_abs"] <= last_target <= right)) or (
            not current and last_target is not None):
        raise ValueError("The current target lacks an in-prefix anchor")
    with wave.open(row["wav_path"], "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected mono 16 kHz PCM16")
        if origin + cutoff > source.getnframes():
            raise ValueError("Onset prefix exceeds source waveform")
        source.setpos(origin)
        pcm = source.readframes(cutoff)
    if len(pcm) != 2 * cutoff or sha256(pcm).hexdigest() != row["prefix_pcm_sha256"]:
        raise ValueError("Onset prefix PCM mismatch")
    tokenizer = model.tokenizer
    forbidden = set(model._stop_token_ids) | set(getattr(tokenizer, "all_special_ids", ()))
    ids = [tokenizer.encode(text, add_special_tokens=False) for text in [*history, current, missed + current]]
    if any(len(tokens) >= DECODE_CAP or forbidden.intersection(tokens) for tokens in ids) or not ids[-3] or (
            len(ids[-1]) != row["withheld_target_tokens"] or bool(ids[-2]) != bool(current)):
        raise ValueError("Onset tokenization drifted or does not leave room for EOS")
    turns = [((turn_index + 1) * CHUNK, tokens) for turn_index, tokens in enumerate(ids[:-3])]
    complete = [*turns, (index * CHUNK, ids[-3]), (cutoff, ids[-2])]
    withheld = [*turns, (index * CHUNK, []), (cutoff, ids[-1])]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0, complete, withheld

"""Talk-grouped causal-prefix data and training helpers for Probe revision."""

from __future__ import annotations

from hashlib import sha256
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from proposed_modules.word_completeness_probe import (
    WordCompletenessProbe,
    extract_tail_boundary_candidates,
)
from stage01.causal_boundaries import CAP, CHUNK, FRAME, acoustic_plan, reference_cut
from stage01.train_probe import parse_word_spans

SAMPLE_RATE = 16000


def talk_id(record: Dict[str, Any]) -> str:
    return Path(record["wav_path"]).stem


def split_records_by_talk(
    records: Sequence[Dict[str, Any]],
    *,
    dev_fraction: float = 0.1,
    seed: int = 20261214,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError("dev_fraction must be between zero and one")
    talk_ids = sorted({talk_id(record) for record in records})
    if len(talk_ids) < 2:
        raise ValueError("At least two distinct talks are required for a grouped split")
    ranked = sorted(talk_ids, key=lambda value: sha256(f"{seed}:{value}".encode()).digest())
    dev_count = min(len(ranked) - 1, max(1, round(len(ranked) * dev_fraction)))
    dev_talks = set(ranked[:dev_count])
    train_records = [record for record in records if talk_id(record) not in dev_talks]
    dev_records = [record for record in records if talk_id(record) in dev_talks]
    if not train_records or not dev_records:
        raise ValueError("Grouped split produced an empty partition")
    if {talk_id(record) for record in train_records} & {talk_id(record) for record in dev_records}:
        raise ValueError("Talk leakage across grouped train/dev split")
    return train_records, dev_records


def crop_word_spans_to_window(
    spans_sec: Sequence[Tuple[float, float]],
    *,
    window_start_sample: int,
    window_end_sample: int,
) -> List[Tuple[float, float]]:
    if not 0 <= window_start_sample < window_end_sample:
        raise ValueError("Invalid causal feature window")
    local_spans = []
    for start_sec, end_sec in spans_sec:
        start_sample = round(start_sec * SAMPLE_RATE)
        end_sample = round(end_sec * SAMPLE_RATE)
        if min(end_sample, window_end_sample) > max(start_sample, window_start_sample):
            # Keep the real word bounds in window coordinates. The label builder
            # clips frame writes, while these signed bounds preserve an onset before
            # the left window edge and an end after the currently visible cut.
            local_spans.append(((start_sample - window_start_sample) / SAMPLE_RATE,
                                (end_sample - window_start_sample) / SAMPLE_RATE))
    return local_spans


def collect_causal_prefix_examples(
    record: Dict[str, Any],
    waveform: np.ndarray,
    *,
    encode: Callable[[np.ndarray, int], torch.Tensor],
    trajectory_probe: WordCompletenessProbe | None = None,
    history_seed: int = 20261214,
) -> List[Dict[str, Any]]:
    audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Cannot collect causal features from empty audio")
    if audio.size > SAMPLE_RATE * 30:
        raise ValueError("Training utterance exceeds the Whisper 30-second input limit")
    spans_sec = parse_word_spans(record)
    spans_samples = [(round(start * SAMPLE_RATE), round(end * SAMPLE_RATE))
                     for start, end in spans_sec]
    if not np.isfinite(audio).all():
        raise ValueError("Nonfinite PCM")
    rng = random.Random(f"{history_seed}:{record['id']}")
    examples = []
    cursor = 0
    retained_frames = 0
    while cursor < audio.size:
        end_sample = min(cursor + CHUNK, int(audio.size))
        is_final = end_sample == audio.size
        if cursor and not is_final and trajectory_probe is None:
            retained_frames = min(cursor // FRAME, rng.randint(0, CAP))
        window_start = cursor - retained_frames * FRAME
        if window_start < 0:
            raise ValueError("Retained waveform starts before the utterance")
        if not is_final:
            current_samples = end_sample - window_start
            raw_states = encode(audio[:end_sample], current_samples)
            if raw_states.ndim == 3:
                if raw_states.shape[0] != 1:
                    raise ValueError("Expected one utterance per causal prefix")
                raw_states = raw_states[0]
            expected_frames = round(current_samples / FRAME)
            if raw_states.ndim != 2 or raw_states.shape[0] != expected_frames:
                raise ValueError("Causal encoder frame count does not match received waveform")
            if not torch.isfinite(raw_states).all().item():
                raise ValueError("Nonfinite causal Whisper states")
            cut_reference = reference_cut(spans_samples, end_sample)
            examples.append({
                "features": raw_states.detach().to(device="cpu", dtype=torch.float16).contiguous(),
                "spans": crop_word_spans_to_window(
                    spans_sec,
                    window_start_sample=window_start,
                    window_end_sample=end_sample,
                ),
                "metadata": {
                    "talk_id": talk_id(record),
                    "id": record.get("id", ""),
                    "cut_sample": end_sample,
                    "window_start_sample": window_start,
                    "encoder_start_sample": max(0, window_start - 15 * SAMPLE_RATE),
                    "source_offset": round(record.get("offset_sec", 0) * SAMPLE_RATE),
                    "frames": expected_frames,
                    "received_old_frames": retained_frames,
                    "reference_category": cut_reference["category"],
                    "reference_main": cut_reference["main"],
                    "word_start_sample": cut_reference.get("start"),
                    "word_end_sample": cut_reference.get("end"),
                    "required_frames": cut_reference.get("required"),
                },
            })
        if not is_final and trajectory_probe is not None:
            boundary_probs, unfinished_probs, active_probs = trajectory_probe.predict_probs(
                raw_states.unsqueeze(0)
            )
            boundary = extract_tail_boundary_candidates(
                boundary_probs[0].detach().cpu(),
                unfinished_probs[0].detach().cpu(),
                active_probs[0].detach().cpu(),
                max_subword_holdback_frames=CAP,
            )
            retained_frames = acoustic_plan(boundary, expected_frames)["planned"]
        cursor = end_sample
    return examples


GROUP_TARGETS = {"word": 0.4, "boundary": 0.4, "silence": 0.2}


def cut_weights(counts: Dict[str, int]) -> Dict[str, float]:
    if any(counts.get(group, 0) <= 0 for group in GROUP_TARGETS):
        raise ValueError("C is not estimable with a missing training group")
    total = sum(counts.values())
    raw = {k: min(10.0, a * total / counts[k]) for k, a in GROUP_TARGETS.items()}
    mean = sum(raw[k] * counts[k] for k in raw) / total
    return {k: weight / mean for k, weight in raw.items()}


def choose_checkpoint(results: Sequence[dict]) -> dict | None:
    eligible = [r for r in results if r["precision"] is not None and r["precision"] >= .95
                and r["silence"]["rate"] is not None and r["silence"]["rate"] <= .05
                and r["over_cap"] == 0 and r["positive"] > 0]

    def key(r):
        boundary = r["boundary"]["rate"]
        return (-r["full"], boundary if boundary is not None else 1.0, r["epoch"], r["arm"])

    return min(eligible, key=key, default=None)

"""Current-turn CE for paired complete and withheld committed histories."""

from __future__ import annotations

from hashlib import sha256
import wave

import numpy as np
import torch
from torch.nn import functional as F

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import autocast_context
from stage01.train_multiturn_sft import TurnTargets, build_teacher_forced_input


CHUNK = 15_360
DECODE_CAP = 48
AUX_COEFFICIENT = 0.25


def load_recovery_pair(
    row: dict, model: WhisperQwenSTModel,
) -> tuple[np.ndarray, TurnTargets, TurnTargets]:
    """Read only the verified available prefix and construct the two committed contexts."""
    index = row["current_turn_index"]
    start = row["start_sample"]
    cutoff = row["cutoff_samples"]
    covered = row["complete_history"]
    missing = row["withheld_history"]
    target = row["withheld_target_zh"]
    if (type(index) is not int or index < 1 or type(start) is not int or start < 0
            or type(cutoff) is not int or cutoff != (index + 1) * CHUNK or row["natural_end"] is not False
            or not isinstance(covered, list) or len(covered) != index
            or any(not isinstance(text, str) for text in covered)
            or not isinstance(target, str) or not target.strip() or covered[-1] != target
            or missing != covered[:-1] + [""] or row["complete_target_zh"] != ""):
        raise ValueError(f"{row['id']}: invalid nonfinal recovery pair")
    with wave.open(row["wav_path"], "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{row['id']}: expected mono 16 kHz PCM16")
        if start + cutoff > source.getnframes():
            raise ValueError(f"{row['id']}: recovery prefix exceeds source waveform")
        source.setpos(start)
        pcm = source.readframes(cutoff)
    if len(pcm) != 2 * cutoff or sha256(pcm).hexdigest() != row["prefix_pcm_sha256"]:
        raise ValueError(f"{row['id']}: recovery prefix PCM mismatch")
    forbidden = set(model._stop_token_ids) | set(getattr(model.tokenizer, "all_special_ids", ()))
    history_tokens = [model.tokenizer.encode(text, add_special_tokens=False) for text in covered]
    if (not history_tokens[-1] or any(len(tokens) >= DECODE_CAP or forbidden.intersection(tokens)
                                     for tokens in history_tokens)):
        raise ValueError(f"{row['id']}: invalid recovery history tokens")
    shared = [((turn + 1) * CHUNK, ids) for turn, ids in enumerate(history_tokens[:-1])]
    body = history_tokens[-1]
    wav = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    return wav, [*shared, (index * CHUNK, body), (cutoff, [])], [*shared, (index * CHUNK, []), (cutoff, body)]


def current_recovery_loss(
    model: WhisperQwenSTModel, wav: np.ndarray, turns: TurnTargets,
) -> tuple[torch.Tensor, int]:
    """Project labels only at the current turn; history remains input, not a CE target."""
    if (len(turns) < 2 or len(wav) != len(turns) * CHUNK
            or any(end != (index + 1) * CHUNK for index, (end, _) in enumerate(turns))):
        raise ValueError("Recovery loss requires an exact nonfinal 960 ms grid")
    inputs, positions, labels = build_teacher_forced_input(model, wav, turns, natural_end=False)
    count = len(turns[-1][1]) + 1
    with autocast_context(model.device, model.dtype):
        logits = model.llm(inputs_embeds=inputs, logits_to_keep=positions[-count:],
                           use_cache=False, return_dict=True).logits
    return F.cross_entropy(logits.squeeze(0).float(), labels[-count:]), count


def combine_recovery_losses(
    primary: torch.Tensor, covered: torch.Tensor, withheld: torch.Tensor, *, enabled: bool,
) -> torch.Tensor:
    """Equal primary and covered terms; change only supervision on the withheld context."""
    covered_weight, withheld_weight = recovery_weights(enabled=enabled)
    return primary + covered_weight * covered + withheld_weight * withheld


def recovery_weights(*, enabled: bool) -> tuple[float, float]:
    return AUX_COEFFICIENT, AUX_COEFFICIENT if enabled else 0.0


def auxiliary_weight(
    base: float, token_count: int, *, mode: str, mean_token_count: float,
) -> float:
    """Return a row- or token-balanced coefficient for one auxiliary example."""
    if base == 0.0:
        return 0.0
    if mode == "row":
        return base
    if mode != "token":
        raise ValueError(f"Unknown auxiliary weighting mode: {mode}")
    if token_count <= 0 or mean_token_count <= 0:
        raise ValueError("Auxiliary token counts and their mean must be positive")
    return base * token_count / mean_token_count

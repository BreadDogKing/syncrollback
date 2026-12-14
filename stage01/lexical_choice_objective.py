"""Conditional preference between two reviewed streaming content tokens."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

import torch
from torch.nn.functional import softplus

if TYPE_CHECKING:
    import numpy as np

    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from stage01.train_multiturn_sft import TurnTargets

_CHUNK_SAMPLES = 15_360


def observed_lexical_choice(
    preferred: Sequence[int], rejected: Sequence[int], native: Sequence[int], *, stop_token_ids: Collection[int],
) -> tuple[tuple[int, ...], int, int]:
    """Locate a divergence only when the native draft contains the full reviewed rejection."""
    preferred_ids, rejected_ids = tuple(preferred), tuple(rejected)
    if not preferred_ids or not rejected_ids:
        raise ValueError("Expected two nonempty body continuations")
    if any(type(token_id) is not int or token_id < 0 or token_id in stop_token_ids
           for token_id in (*preferred_ids, *rejected_ids)):
        raise ValueError("Lexical choices must contain body token IDs only")
    for index, (correct, wrong) in enumerate(zip(preferred_ids, rejected_ids)):
        if correct != wrong:
            if tuple(native[:len(rejected_ids)]) != rejected_ids:
                raise ValueError("Native draft does not contain the complete rejected prefix")
            return preferred_ids[:index], correct, wrong
    raise ValueError("Alternatives have no unambiguous body-token divergence")


def lexical_choice_loss(logits: torch.Tensor, *, preferred: int, rejected: int) -> torch.Tensor:
    """Raise one reviewed body token relative to another on a single shared prediction row."""
    if (logits.ndim != 1 or not logits.is_floating_point() or preferred == rejected
            or not 0 <= preferred < logits.shape[0] or not 0 <= rejected < logits.shape[0]):
        raise ValueError("Expected one floating vocabulary row and two distinct valid token IDs")
    return softplus(logits[rejected].float() - logits[preferred].float())


def nonfinal_lexical_logits(model: WhisperQwenSTModel, wav: np.ndarray, turns: TurnTargets) -> torch.Tensor:
    """Keep the shared body prefix and all committed context, but nothing after the queried position."""
    from proposed_modules.device_compat import autocast_context
    from stage01.train_multiturn_sft import build_teacher_forced_input

    if (not turns or len(wav) != _CHUNK_SAMPLES * len(turns)
            or any(end != index * _CHUNK_SAMPLES for index, (end, _) in enumerate(turns, 1))
            or set(turns[-1][1]).intersection(model._stop_token_ids)):
        raise ValueError("Lexical scoring requires an exact nonfinal 960 ms schedule and body prefix")
    embeds, positions, labels = build_teacher_forced_input(model, wav, turns, natural_end=False)
    if labels.numel() != sum(len(tokens) + 1 for _, tokens in turns) or labels[-1].item() != model._im_end_id:
        raise RuntimeError("Unexpected lexical teacher-forcing layout")
    end = int(positions[-1].item()) + 1
    if not 0 < end < embeds.shape[1]:
        raise RuntimeError("Expected the turn closure after the lexical prediction position")
    with autocast_context(model.device, model.dtype):
        output = model.llm(inputs_embeds=embeds[:, :end, :].contiguous(), logits_to_keep=1,
                           use_cache=False, return_dict=True).logits
    if output.ndim != 3 or output.shape[:2] != (1, 1):
        raise RuntimeError("Expected one shared-prefix prediction vector")
    return output[0, 0]

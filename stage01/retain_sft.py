"""Causal draft/commit teacher forcing for streaming translation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from proposed_modules.device_compat import autocast_context
from stage01.open_empty import transition
from stage01.retain_schedule import verify_schedule
from stage01.train_multiturn_sft import MultiTurnLoRA, TurnTargets


@dataclass
class Turn:
    prefix: torch.Tensor
    speech: torch.Tensor
    close: torch.Tensor
    suffix_size: int
    labels: list[int]
    retain: int


@dataclass
class Tree:
    inputs: torch.Tensor
    positions: torch.Tensor
    mask: torch.Tensor
    predict: torch.Tensor
    labels: torch.Tensor
    branches: list[tuple[int, int, int]]


def audio_digest(wav: np.ndarray) -> str:
    return hashlib.sha256((wav * 32768).astype("<i2").tobytes()).hexdigest()


def encode_turns(model, wav: np.ndarray, turns: TurnTargets, natural_end: bool,
                 rows: list[dict]) -> tuple[torch.Tensor, list[Turn]]:
    verify_schedule([end for end, _ in turns], rows)
    if len(wav) != turns[-1][0] or model.whisper_left_context_ms != 15000:
        raise ValueError("Audio length or left context drift")
    with torch.no_grad():
        system = model._streaming_system_prompt_embeds("zh")
        regular = model._streaming_user_audio_prompt_embeds("zh")
        final = (model._streaming_user_audio_prompt_embeds("zh", is_final_turn=True)
                 if natural_end and model.explicit_end_of_speech else regular)
        end_ids = model.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        if not end_ids or end_ids[0] != model._im_end_id:
            raise ValueError("Unexpected closure")
    result = []
    for (end, ids), row in zip(turns, rows, strict=True):
        raw, speech = model.encode_speech_with_raw_states(wav[:end], row["cur_samples"])
        keys = ("encoder_start_sample", "raw_start_frame", "raw_end_frame")
        if (model.last_speech_slice != {k: row[k] for k in keys}
                or raw.shape[1] != row["size"] or speech.shape[1] != row["size"]):
            raise ValueError("Whisper slice drift")
        prefix, suffix = final if row["final"] else regular
        with torch.no_grad():
            close = torch.cat((suffix, model._encode_ids_embeds([*ids, *end_ids])), dim=1)
        result.append(Turn(prefix, speech, close, suffix.shape[1], [*ids, model._im_end_id], row["retain"]))
    return system, result


def build_tree(system: torch.Tensor, turns: list[Turn], *, open_empty: bool = False,
               max_open_empty_turns: int = 8) -> Tree:
    """Pack each fork as [shared audio, draft tail + text, commit text].

    The physical sequence is causal. Each draft-exclusive interval is hidden
    from every row after its end. Logical positions resume at its start.
    """
    pieces = [system]
    positions = list(range(system.shape[1]))
    logical = len(positions)
    predict, labels, branches = [], [], []
    streak = 0
    for index, t in enumerate(turns):
        final = index == len(turns) - 1
        action = transition(open_empty=open_empty, max_open_empty_turns=max_open_empty_turns,
                            open_streak=streak, turn_is_open=bool(streak),
                            is_final_turn=final, is_empty_turn=len(t.labels) == 1)
        streak = action.next_open_streak
        prefix = t.prefix if action.write_prefix else t.prefix[:, :0]
        retain = min(t.retain, t.speech.shape[1]) if open_empty else t.retain
        if open_empty and (retain < 0 or (final and retain)):
            raise ValueError("Invalid retained frames or undrained final turn")
        pieces.extend((prefix, t.speech, t.close))
        n = prefix.shape[1] + t.speech.shape[1]
        start = len(positions) + n + t.suffix_size - 1
        predict.extend(range(start, start + len(t.labels)))
        labels.extend(t.labels)
        close = t.close.shape[1]
        positions.extend(range(logical, logical + n + close))
        logical += n - retain
        if action.stay_open:
            # Even R0 must hide the supervised, draft-only closure.
            end = len(positions)
            branches.append((end - close - retain, end, end))
            continue
        if retain:
            end = len(positions)
            branches.append((end - close - retain, end, end + close))
            pieces.append(t.close)
            positions.extend(range(logical, logical + close))
        logical += close
    size = len(positions)
    # Construct on host to avoid many small device launches and dtype-dependent tril kernels.
    allowed = torch.ones((size, size), dtype=torch.bool).tril_()
    for begin, end, _ in branches:
        allowed[end:, begin:end] = False
    device = system.device
    return Tree(torch.cat(pieces, dim=1), torch.tensor([positions], device=device),
                allowed[None, None].to(device), torch.tensor(predict, device=device),
                torch.tensor(labels, device=device), branches)


def tree_logits(model, tree: Tree) -> torch.Tensor:
    with autocast_context(model.device, model.dtype):
        return model.llm(inputs_embeds=tree.inputs, attention_mask=tree.mask,
                         position_ids=tree.positions, logits_to_keep=tree.predict,
                         use_cache=False, return_dict=True).logits.squeeze(0)


def reference_logits(model, system: torch.Tensor, turns: list[Turn]) -> torch.Tensor:
    """Independent differentiable per-turn reconstruction. Only for short controls."""
    history = [system]
    logits = []
    for t in turns:
        draft = torch.cat([*history, t.prefix, t.speech, t.close], dim=1)
        first = draft.shape[1] - t.close.shape[1] + t.suffix_size - 1
        query = torch.arange(first, first + len(t.labels), device=model.device)
        with autocast_context(model.device, model.dtype):
            logits.append(model.llm(inputs_embeds=draft, logits_to_keep=query, use_cache=False,
                                    return_dict=True).logits.squeeze(0))
        history.extend((t.prefix, t.speech[:, :t.speech.shape[1] - t.retain], t.close))
    return torch.cat(logits, dim=0)


class RetainLoRA(MultiTurnLoRA):
    def __init__(self, backbone, *, rank: int, joint_adapter: bool = True,
                 open_empty: bool = False, max_open_empty_turns: int = 8) -> None:
        super().__init__(backbone, rank=rank, joint_adapter=joint_adapter)
        self.open_empty = open_empty
        self.max_open_empty_turns = max_open_empty_turns
        self.backbone.llm.get_base_model().model.recompute_retain_layers = True

    def forward(self, wav: np.ndarray, turns: TurnTargets, natural_end: bool, plan: dict, *,
                return_evidence: bool = False):
        if audio_digest(wav) != plan["pcm_sha256"]:
            raise ValueError("Training audio changed")
        system, parts = encode_turns(self.backbone, wav, turns, natural_end, plan["turns"])
        tree = build_tree(system, parts, open_empty=self.open_empty,
                          max_open_empty_turns=self.max_open_empty_turns)
        logits = tree_logits(self.backbone, tree)
        loss = F.cross_entropy(logits.float(), tree.labels)
        if return_evidence:
            return loss, system, parts, tree, logits
        return loss

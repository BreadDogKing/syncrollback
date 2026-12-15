"""Read-only, single-example Qwen3 diagnostics for unsliced full causal KV.

A row is the query immediately before or after an accepted token. No action
is returned to draft_turn. Only the requested rows are materialized on CPU.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

import torch


def causal_rows(q: torch.Tensor, k: torch.Tensor, scale: float, positions: list[int]) -> torch.Tensor:
    """Reconstruct [layer, query head, row, key] with a full KV denominator."""
    layers, heads, rows, width = q.shape
    groups, keys = k.shape[1:3]
    if (k.shape != (layers, groups, keys, width) or heads % groups or rows != len(positions)
            or not positions or min(positions) < 0 or max(positions) >= keys):
        raise ValueError("Inconsistent GQA rows")
    q = q.float().reshape(layers, groups, heads // groups * rows, width)
    scores = (q @ k.float().transpose(-2, -1)).view(layers, heads, rows, keys)
    hidden = torch.arange(keys)[None, :] > torch.tensor(positions)[:, None]
    return (scores * scale).masked_fill_(hidden, -torch.inf).softmax(-1)


class AlignmentRows:
    """Observe greedy decoding or forced replay. Call finish once per turn."""

    capture_causal_mask = True

    def __init__(self, config, forced_tokens: Optional[int] = None):
        if getattr(config, "use_sliding_window", False) or getattr(config, "sliding_window", None):
            raise ValueError("Requires full attention")
        self.layers = config.num_hidden_layers
        self.heads = config.num_attention_heads
        self.groups = config.num_key_value_heads
        self.forced_tokens = forced_tokens
        self.queries = defaultdict(list)
        self.keys = {}
        self.positions = defaultdict(list)
        self.masks = {}
        self.scales = set()
        self.references = []
        self.check = False

    def start_turn(self, *, audio_start_pos, audio_end_pos):
        self.audio = (audio_start_pos, audio_end_pos)

    def record_mask(self, layer, mask):
        self.masks[layer] = mask

    def record_rotated_qk(self, *, layer_idx, query_states, key_states, scaling):
        q, k = query_states, key_states
        if q.shape[:2] != (1, self.heads) or k.shape[:2] != (1, self.groups):
            raise ValueError("Expected unpadded single-example GQA")
        n = k.shape[-2]
        take = 1 if self.forced_tokens is None else self.forced_tokens + 1
        if take > q.shape[-2]:
            raise ValueError("Missing forced rows")
        pos = list(range(n - take, n))
        mask = self.masks.pop(layer_idx)
        # Every layer receives the same full mask. Check the rows against the
        # deployed mask before replacing it by a triangular CPU mask.
        if layer_idx == 0 and mask is not None:
            actual = mask[0, 0, -take:, :n].cpu()
            expected = torch.arange(n)[None, :] <= torch.tensor(pos)[:, None]
            if actual.dtype != torch.bool:
                if not ((actual == 0) | (actual < -1e4)).all():
                    raise ValueError("Unexpected additive bias")
                actual = actual == 0
            if not torch.equal(actual, expected):
                raise ValueError("Masked or padded KV")
        if mask is None and q.shape[-2] > 1 and n != q.shape[-2]:
            raise ValueError("Implicit causal mask has nonzero prefix")
        self.queries[layer_idx].append(q[0, :, -take:])
        self.keys[layer_idx] = k[0]
        self.scales.add(scaling)
        self.positions[layer_idx].extend(pos)
        if self.check and layer_idx in (0, self.layers // 2, self.layers - 1):
            # Independent head-indexed check against each live KV, including
            # the prefill keys before subsequent cache updates.
            h = self.heads - 2
            head = h // (self.heads // self.groups)
            self.references.append((layer_idx, h, pos, q[0, h, -take:].cpu().float(),
                                    k[0, head].cpu().float()))

    def stop_turn(self):
        pass

    def collect_draft_to_audio_attention(self, count):
        self.count = count
        return None

    def finish(self, count: int, audio_columns: list[int]):
        pos = self.positions[0]
        if (len(self.keys) != self.layers or len(self.scales) != 1 or len(pos) != count + 1
                or pos != list(range(pos[0], pos[0] + count + 1))
                or any(self.positions[i] != pos for i in range(self.layers))
                or not audio_columns or min(audio_columns) < 0 or max(audio_columns) > pos[0]
                or len(set(audio_columns)) != len(audio_columns)):
            raise ValueError("Missing layer, row or audio key")
        scale, = self.scales
        q = torch.stack([torch.cat(self.queries[i], 1) for i in range(self.layers)]).cpu()
        k = torch.stack([self.keys[i] for i in range(self.layers)]).cpu()
        probs = causal_rows(q, k, scale, pos)
        if not torch.isfinite(probs).all():
            raise ValueError("Nonfinite attention")
        errors, mismatches = [], 0
        for layer, head, rows, query, keys in self.references:
            for p, row in zip(rows, query):
                ref = torch.mv(keys[:p + 1], row).mul(scale).softmax(0)
                got = probs[layer, head, p - pos[0], :p + 1]
                errors.append(float((got - ref).abs().max()))
                mismatches += int(got.argmax() != ref.argmax())
        stats = dict(positions=pos, sum_error=float((probs.sum(-1) - 1).abs().max()),
                     ref_rows=len(errors), ref_error=max(errors, default=None), ref_peak_diff=mismatches)
        audio = probs.index_select(-1, torch.tensor(audio_columns)).flatten(0, 1)
        self.queries.clear()
        self.keys.clear()
        return audio, stats

    def finish_full_argmax(self, count: int) -> tuple[torch.Tensor, list[int]]:
        """Return argmax key positions without materializing dense probabilities.

        The result has shape [layers, query_heads, count + 1]. It matches the
        full-sequence argmax used in AlignAtt4LLM's Translation Score.
        """
        pos = self.positions[0]
        if (len(self.keys) != self.layers or len(self.scales) != 1 or len(pos) != count + 1
                or pos != list(range(pos[0], pos[0] + count + 1))
                or any(self.positions[i] != pos for i in range(self.layers))):
            raise ValueError("Missing layer, row or key")
        scale, = self.scales
        if self.heads % self.groups or scale <= 0:
            raise ValueError("Invalid group size or attention scale")
        # record_rotated_qk already removed the batch dimension. Keep every
        # query head, including all queries sharing the same grouped key.
        rows = len(pos)
        keys = pos[-1] + 1
        hidden = torch.arange(keys)[None, :] > torch.tensor(pos)[:, None]
        layer_argmax = []
        for layer in range(self.layers):
            q = torch.cat(self.queries[layer], dim=1).cpu().float()
            k = self.keys[layer].cpu().float()
            if q.shape != (self.heads, rows, k.size(-1)) or k.shape[:2] != (self.groups, keys):
                raise ValueError("Inconsistent Q/K shape")
            grouped = q.reshape(self.groups, -1, k.size(-1))
            scores = (grouped @ k.transpose(-2, -1)).view(self.heads, rows, keys)
            scores.mul_(scale).masked_fill_(hidden, -torch.inf)
            winners = scores.max(dim=-1)
            if not torch.isfinite(winners.values).all():
                raise ValueError("Invalid attention score")
            layer_argmax.append(winners.indices)
        result = torch.stack(layer_argmax)
        self.queries.clear()
        self.keys.clear()
        return result, pos

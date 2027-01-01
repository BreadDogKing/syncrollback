"""Compute exact probability-averaged peaks for full-sequence head groups."""
from __future__ import annotations

import torch

from stage01.alignatt_diagnostic import causal_rows


def full_group_peaks(observer, count: int, head_sets: dict[str, list[int]]):
    """Return per-head argmax and exact group argmax over causal probabilities.

    head_sets contains flat layer/head indices. Probabilities are averaged
    across every member before the peak is selected, matching group TS.
    """
    pos = observer.positions[0]
    if (len(observer.keys) != observer.layers or len(observer.scales) != 1
            or len(pos) != count + 1 or pos != list(range(pos[0], pos[0] + count + 1))
            or any(observer.positions[i] != pos for i in range(observer.layers))):
        raise ValueError("missing layer or query row")
    scale, = observer.scales
    key_count = pos[-1] + 1
    if scale <= 0 or observer.heads % observer.groups:
        raise ValueError("invalid GQA configuration")

    active = {}
    for name, indices in head_sets.items():
        if (not indices or len(set(indices)) != len(indices)
                or min(indices) < 0 or max(indices) >= observer.layers * observer.heads):
            raise ValueError("invalid head set")
        active[name] = [[] for _ in range(observer.layers)]
        for index in indices:
            layer, head = divmod(index, observer.heads)
            active[name][layer].append(head)

    sums = {name: torch.zeros((count + 1, key_count), dtype=torch.float64) for name in active}
    single_heads = []
    for layer in range(observer.layers):
        query = torch.cat(observer.queries[layer], dim=1).cpu()
        key = observer.keys[layer].cpu()
        if (query.shape != (observer.heads, count + 1, key.size(-1))
                or key.shape[:2] != (observer.groups, key_count)):
            raise ValueError("invalid query or key shape")
        probabilities = causal_rows(query[None], key[None], scale, pos)[0]
        if not torch.isfinite(probabilities).all():
            raise ValueError("nonfinite attention probabilities")
        single_heads.append(probabilities.argmax(-1))
        for name, heads_by_layer in active.items():
            members = heads_by_layer[layer]
            if members:
                selected = probabilities if members == list(range(observer.heads)) else probabilities[members]
                sums[name].add_(selected.sum(dim=0, dtype=torch.float64))

    observer.queries.clear()
    observer.keys.clear()
    group_peaks = {
        name: (total / len(head_sets[name])).argmax(-1)
        for name, total in sums.items()
    }
    return torch.stack(single_heads), pos, group_peaks

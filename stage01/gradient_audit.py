"""Gradient coverage and observed updates for the first two scheduled steps."""
from __future__ import annotations

import torch


def group_name(name: str) -> str:
    if name.startswith("backbone.speech_adapter."):
        return "adapter"
    for key in ("lora_A", "lora_B"):
        if f".{key}." in name:
            return key
    raise ValueError(f"Unexpected trainable parameter {name}")


def inspect_gradients(named, detailed: bool):
    """Return exact tensor coverage before clipping. A zero gradient is allowed."""
    members = [(n, p) for n, p in named.items() if p.requires_grad]
    missing = [n for n, p in members if p.grad is None]
    if missing:
        raise RuntimeError(f"Disconnected gradient: {missing}")
    peaks = torch.stack([p.grad.detach().abs().amax().float() for _, p in members])
    if not bool(torch.isfinite(peaks).all()):
        raise RuntimeError("Nonfinite gradient")
    if not detailed:
        return None
    return {n: (peak, p.detach().cpu().clone())
            for (n, p), peak in zip(members, peaks.tolist(), strict=True)}


def changes(named, before, step, lr, weight_decay, previous):
    """Report observed differences; distinguish measured zeros from possible rounding."""
    groups = {}
    for n, (peak, old) in before.items():
        group = group_name(n)
        row = groups.setdefault(group, dict(total=0, nonzero=0, changed=0, unchanged={}))
        row["total"] += 1
        row["nonzero"] += int(peak != 0)
        current = named[n].detach().cpu()
        if not torch.isfinite(current).all():
            raise RuntimeError("Nonfinite parameter after update")
        if not torch.equal(old, current):
            row["changed"] += 1
            continue
        if peak == 0:
            reason = "zero_gradient"
            if group == "lora_A" and step == 1:
                reason = "zero_gradient_consistent_with_zero_B"
            if lr * weight_decay < torch.finfo(old.dtype).eps:
                reason += "_decay_below_epsilon"
        else:
            reason = "nonzero_gradient_no_observable_delta_check_rounding_or_optimizer"
        row["unchanged"][reason] = row["unchanged"].get(reason, 0) + 1
    for key, row in groups.items():
        last = previous.get(key)
        row["persistent_zero_gradient"] = bool(last and not last["nonzero"] and not row["nonzero"])
        row["persistent_no_change"] = bool(last and not last["changed"] and not row["changed"])
    return groups

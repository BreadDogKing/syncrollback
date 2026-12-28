"""Qwen3 Raw-KV Patch + Native SDPA Fast-DOA Rotated Q/K Hook.

Extends SimPOTrans's `qwen3_raw_kv.py` (which stores un-rotated Raw K/V in
`DynamicCache` and reapplies RoPE dynamically so arbitrary KV pruning preserves
contiguous positional encodings) with a zero-overhead observer hook right after
`q_norm`/`k_norm` + `past_key_values.update` + `apply_rotary_pos_emb` and right
before `attention_interface`.

Why this matters on Ascend 910B:
- Qwen3 uses GQA (32 Q heads / 8 KV heads) + QK-Norm.
- Standard `output_attentions=True` forces `eager` attention and materializes
  `O(L^2)` attention tensors across all 36 layers, causing severe slowdowns/OOM.
- By tapping `query_states` and `key_states` right before `SDPA`, `FastDOAObserver`
  computes ONLY the tiny `[B, H_active, Q_len, audio_len]` cross-attention slice
  on the 8 calibrated alignment heads while keeping `SDPA` active everywhere!
"""

from __future__ import annotations

import contextlib
import threading
import types
from typing import Any, Iterator, Optional

import torch

_OBSERVER_TLS = threading.local()


def get_active_fast_doa_observer() -> Optional[Any]:
    return getattr(_OBSERVER_TLS, "observer", None)


def set_active_fast_doa_observer(observer: Optional[Any]) -> None:
    _OBSERVER_TLS.observer = observer


@contextlib.contextmanager
def fast_doa_observer_context(observer: Optional[Any]) -> Iterator[None]:
    """Thread-safe context manager that attaches a `FastDOAObserver` during `generate()`."""
    prev = get_active_fast_doa_observer()
    set_active_fast_doa_observer(observer)
    try:
        yield
    finally:
        set_active_fast_doa_observer(prev)


def _get_qwen3_base_model(model: torch.nn.Module) -> torch.nn.Module:
    cur: Any = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "model"):
        return cur.model
    return cur


def _qwen3_model_raw_kv_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values=None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
):
    from transformers.models.qwen3 import modeling_qwen3 as qwen3

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("Specify exactly one of input_ids or inputs_embeds.")

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if use_cache and past_key_values is None:
        past_key_values = qwen3.DynamicCache(config=self.config)

    if cache_position is None:
        past_seen_tokens = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + inputs_embeds.shape[1],
            device=inputs_embeds.device,
        )

    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": self.config,
            "input_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {"full_attention": qwen3.create_causal_mask(**mask_kwargs)}
        if self.has_sliding_layers:
            causal_mask_mapping["sliding_attention"] = (
                qwen3.create_sliding_window_causal_mask(**mask_kwargs)
            )

    hidden_states = inputs_embeds
    query_position_embeddings = self.rotary_emb(hidden_states, position_ids)

    raw_key_position_embeddings = None
    if past_key_values is not None:
        past_seen_tokens = past_key_values.get_seq_length()
        total_kv_len = past_seen_tokens + hidden_states.shape[1]
        key_position_ids = torch.arange(
            total_kv_len,
            device=hidden_states.device,
            dtype=position_ids.dtype,
        ).unsqueeze(0)
        raw_key_position_embeddings = self.rotary_emb(hidden_states, key_position_ids)

    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
        call = decoder_layer
        if getattr(self, "recompute_retain_layers", False) and torch.is_grad_enabled():
            if past_key_values is not None or use_cache:
                raise ValueError("Retain recomputation requires cache-free training")
            from functools import partial
            from torch.utils.checkpoint import checkpoint
            call = partial(checkpoint, decoder_layer, use_reentrant=False)
        hidden_states = call(
            hidden_states,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=query_position_embeddings,
            raw_key_position_embeddings=raw_key_position_embeddings,
            **kwargs,
        )

    hidden_states = self.norm(hidden_states)
    return qwen3.BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values if use_cache else None,
    )


def _qwen3_attention_raw_kv_fastdoa_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_values=None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
):
    from transformers.models.qwen3 import modeling_qwen3 as qwen3

    raw_key_position_embeddings = kwargs.pop("raw_key_position_embeddings", None)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states = qwen3.apply_rotary_pos_emb(
        query_states,
        query_states,
        cos,
        sin,
    )[0]

    if past_key_values is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(
            key_states,
            value_states,
            self.layer_idx,
            cache_kwargs,
        )
        if raw_key_position_embeddings is None:
            raise RuntimeError(
                "Qwen3 raw KV patch requires raw_key_position_embeddings."
            )
        key_cos, key_sin = raw_key_position_embeddings
        key_states = qwen3.apply_rotary_pos_emb(
            key_states,
            key_states,
            key_cos,
            key_sin,
        )[1]
    else:
        key_states = qwen3.apply_rotary_pos_emb(
            key_states,
            key_states,
            cos,
            sin,
        )[1]

    # --- SyncRollback Fast-DOA Native SDPA Hook (zero eager fallback) ---
    observer = get_active_fast_doa_observer()
    if observer is not None:
        if getattr(observer, "capture_causal_mask", False):
            observer.record_mask(int(self.layer_idx), attention_mask)
        observer.record_rotated_qk(
            layer_idx=int(self.layer_idx),
            query_states=query_states,
            key_states=key_states,
            scaling=float(self.scaling),
        )
    # --------------------------------------------------------------------

    attention_interface = qwen3.eager_attention_forward
    if self.config._attn_implementation != "eager":
        attention_interface = qwen3.ALL_ATTENTION_FUNCTIONS[
            self.config._attn_implementation
        ]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def apply_qwen3_raw_kv_fastdoa_patch(model: torch.nn.Module) -> None:
    """Idempotently patch a Qwen3 model for Raw-KV caching + Fast-DOA SDPA hooks."""
    base_model = _get_qwen3_base_model(model)
    if getattr(base_model, "_raw_kv_fastdoa_patched", False):
        return
    base_model.forward = types.MethodType(_qwen3_model_raw_kv_fastdoa_forward_safe, base_model)
    for layer in base_model.layers:
        layer.self_attn.forward = types.MethodType(
            _qwen3_attention_raw_kv_fastdoa_forward, layer.self_attn
        )
    base_model._raw_kv_fastdoa_patched = True


def _qwen3_model_raw_kv_fastdoa_forward_safe(self, *args, **kwargs):
    return _qwen3_model_raw_kv_forward(self, *args, **kwargs)

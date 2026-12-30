"""Self-contained Whisper-large-v3 + 2-MLP + Qwen3-8B LoRA Streaming Backbone.

Loads `tan-ht/SimulSense` (`translation/en-{zh,de,ja}`) directly from local disk
or HuggingFace Hub, or loads a compact `model.pt` checkpoint — using pure
PyTorch + HuggingFace `transformers` + `peft` (zero `fairseq2` / `vLLM` / CUDA-only deps).

Key SyncRollback capabilities built directly into this backbone:
1. Single-pass Whisper encoding (`encode_speech_with_raw_states`): returns BOTH
   raw Whisper encoder hidden states (for `WordCompletenessProbe`) and adapted
   Qwen3 speech embeddings, avoiding double-encoding Whisper.
2. Zero-leakage incremental multi-turn Raw-KV cache (`StreamingKVState`):
   - `draft_turn(...)` runs `llm.generate()` on a shallow-cloned KV snapshot with
     `FastDOAObserver` hooked natively into `SDPA` (zero `eager` fallback).
   - `commit_turn(...)` commits ONLY `[0, keep_audio_frames)` + `accepted_ids`
     into the persistent Raw-KV cache, so retained tail frames `[keep_audio_frames, S)`
     never enter the committed KV until completed in the next turn.
   - Optional asymmetric Raw-KV pruning (`prune_raw_kv_audio_drop_text_keep`)
     drops oldest audio frames while preserving translated target text history.
"""

from __future__ import annotations

import copy
import json
import argparse
import logging
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .device_compat import (
    autocast_context,
    preferred_attn_implementation,
    preferred_dtype,
    resolve_device,
    set_local_device,
)
from .fast_doa_observer import FastDOAObserver, GenerationStopReason
from .qwen3_raw_kv_fastdoa import (
    apply_qwen3_raw_kv_fastdoa_patch,
    fast_doa_observer_context,
)
from .sync_rollback_processor import TurnKVSpan, prune_raw_kv_audio_drop_text_keep

logger = logging.getLogger(__name__)

LANG_NAME_MAP = {
    "zh": "Chinese",
    "de": "German",
    "ja": "Japanese",
    "fr": "French",
    "es": "Spanish",
    "en": "English",
}
STREAMING_PROMPT_MODES = ("standard", "new_speech_only")

SIMULSENSE_SPECIAL_TOKENS = (
    "<|begintarget|>", "<|audio_start|>", "<|audio_end|>",
    "<|audio_here|>", "<|ASR|>", "<|ST|>",
)
SIMULSENSE_SYSTEM_PROMPT = (
    "You are a professional speech translation assistant. Your task is to:\n"
    "1. Listen carefully to the audio input\n"
    "2. Translate the content into target language natually and fluently\n"
    "3. Preserve the speaker's tone, intent, and cultural nuances\n"
    "4. Handle disfluencies (um, uh, pauses) appropriately - either smooth them out or preserve them based on context\n\n"
    "Provide only the translated text without explanations unless specifically asked."
)
_RELEASE_VOCAB_KEYS = (
    "base_model.model.model.embed_tokens.weight",
    "base_model.model.lm_head.weight",
)
_RELEASE_PROJECTOR_KEYS = {
    "ln_speech.weight": "ln.weight",
    "ln_speech.bias": "ln.bias",
    "llm_proj.0.weight": "proj1.weight",
    "llm_proj.2.weight": "proj2.weight",
}


def configure_simulsense_vocab(tokenizer: Any, llm: nn.Module, weights: Path) -> None:
    from safetensors import safe_open

    tokenizer.add_special_tokens({"additional_special_tokens": list(SIMULSENSE_SPECIAL_TOKENS)})
    size = len(tokenizer)
    special_ids = tokenizer.convert_tokens_to_ids(list(SIMULSENSE_SPECIAL_TOKENS))
    if special_ids != list(range(size - len(SIMULSENSE_SPECIAL_TOKENS), size)):
        raise ValueError(f"Unexpected SimulSense special token IDs: {special_ids}")
    with safe_open(str(weights), framework="pt", device="cpu") as release:
        for key in _RELEASE_VOCAB_KEYS:
            if key not in release.keys():
                raise ValueError(f"Missing SimulSense vocabulary tensor in {weights}: {key}")
            shape = release.get_slice(key).get_shape()
            if len(shape) != 2 or shape[0] != size:
                raise ValueError(f"SimulSense vocabulary mismatch: {key} has {shape}, expected {size} rows")
    llm.resize_token_embeddings(size)
    logger.info("Configured SimulSense vocabulary: rows=%d, special_ids=%s", size, special_ids)


def verify_simulsense_vocab_weights(llm: nn.Module, weights: Path) -> None:
    from safetensors import safe_open

    matrices = (llm.get_input_embeddings().weight, llm.get_output_embeddings().weight)
    with safe_open(str(weights), framework="pt", device="cpu") as release:
        for key, matrix in zip(_RELEASE_VOCAB_KEYS, matrices):
            tensor = release.get_slice(key)
            if list(matrix.shape) != tensor.get_shape():
                raise ValueError(f"Loaded vocabulary shape mismatch for {key}: {list(matrix.shape)}")
            for rows in (slice(0, 8), slice(-len(SIMULSENSE_SPECIAL_TOKENS), None)):
                actual = matrix[rows].detach().cpu()
                if not torch.equal(actual, tensor[rows].to(dtype=actual.dtype)):
                    raise ValueError(f"Loaded SimulSense vocabulary differs from {weights}: {key}")
    logger.info("Verified SimulSense input/output embedding samples against %s", weights)


class SpeechAdapter(nn.Module):
    """Exact SimulSense/SimPOTrans LayerNorm + 2-layer MLP adapter (stride=1, 50 Hz)."""

    def __init__(self, speech_dim: int = 1280, llm_dim: int = 4096) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(speech_dim)
        self.proj1 = nn.Linear(speech_dim, llm_dim, bias=False)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(llm_dim, llm_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj2(self.act(self.proj1(self.ln(x))))


def load_simulsense_projector(adapter: SpeechAdapter, weights: Path) -> None:
    from contextlib import nullcontext

    safe_globals = getattr(torch.serialization, "safe_globals", None)
    with safe_globals([argparse.Namespace]) if safe_globals is not None else nullcontext():
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    source = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else None
    if not isinstance(source, dict):
        raise ValueError(f"Expected a SimulSense model state dictionary in {weights}")
    tensors = {}
    expected = adapter.state_dict()
    for original, target in _RELEASE_PROJECTOR_KEYS.items():
        tensor = source.get(original)
        if not isinstance(tensor, torch.Tensor) or tensor.shape != expected[target].shape:
            raise ValueError(f"Missing or incompatible SimulSense projector tensor {original} in {weights}")
        tensors[target] = tensor
    adapter.load_state_dict(tensors, strict=True)
    logger.info("Loaded SimulSense projector strictly: %s (matched=%d)", weights, len(tensors))


@dataclass
class StreamingKVState:
    """Persistent multi-turn Raw-KV state for one streaming talk/utterance."""

    past_key_values: Any = None
    system_cache_len: int = 0
    turn_spans: List[TurnKVSpan] = field(default_factory=list)
    total_committed_audio_frames: int = 0
    total_committed_text_tokens: int = 0
    turn_index: int = 0
    committed_token_ids: List[int] = field(default_factory=list)
    tgt_lang: str = "zh"
    open_streak: int = 0
    turn_is_open: bool = False


@dataclass
class DraftTurnOutput:
    """Output of a single non-mutating streaming draft turn."""

    draft_token_ids: List[int]
    draft_token_probs: List[float]
    draft_text: str
    stop_reason: GenerationStopReason
    draft_to_audio_attn: Optional[torch.Tensor]  # [T_draft, S]
    num_audio_frames_in_turn: int
    first_step_stop_prob: float = 0.0
    sampling_temperature: float = 0.0
    draft_to_audio_readback: Optional[torch.Tensor] = None
    per_head_readback: Optional[torch.Tensor] = None
    audio_column_map: list[dict[str, int | None]] = field(default_factory=list)
    observer_abstain: bool = False
    initial_stop_overridden: bool = False
    recovery_body_mass: Optional[float] = None


def _clone_dynamic_cache(past_key_values: Any) -> Any:
    """Clone a HuggingFace `DynamicCache` without mutating the committed state."""
    if past_key_values is None:
        return None
    from transformers.cache_utils import DynamicCache

    cloned = DynamicCache()
    if hasattr(past_key_values, "layers"):
        for layer_idx, layer in enumerate(past_key_values.layers):
            cloned.update(layer.keys.clone(), layer.values.clone(), layer_idx)
        return cloned
    if hasattr(past_key_values, "key_cache"):
        for layer_idx, (k, v) in enumerate(
            zip(past_key_values.key_cache, past_key_values.value_cache)
        ):
            cloned.update(k.clone(), v.clone(), layer_idx)
        return cloned
    return copy.deepcopy(past_key_values)


@contextmanager
def _whisper_encoder_padding_mask(encoder: nn.Module, feature_mask: torch.Tensor, dtype: torch.dtype):
    """Inject a real key-padding mask into HF Whisper layers, whose encoder ignores it."""
    stride = encoder.conv2.stride[0]
    valid_keys = feature_mask[:, ::stride].bool()
    frames = valid_keys.shape[-1]
    additive_mask = torch.zeros(
        (valid_keys.shape[0], 1, frames, frames), device=feature_mask.device, dtype=dtype
    )
    additive_mask.masked_fill_(~valid_keys[:, None, None, :], torch.finfo(dtype).min)

    def apply_mask(_layer, args):
        return (args[0], additive_mask, *args[2:])

    handles = []
    try:
        for layer in encoder.layers:
            handles.append(layer.register_forward_pre_hook(apply_mask, prepend=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


class WhisperQwenSTModel(nn.Module):
    """Self-contained Whisper-large-v3 + SpeechAdapter + Qwen3-8B LoRA backbone."""

    def __init__(
        self,
        speech_encoder: nn.Module,
        feature_extractor: Any,
        speech_adapter: SpeechAdapter,
        llm: nn.Module,
        tokenizer: Any,
        *,
        sample_rate: int = 16000,
        frame_rate_hz: int = 50,
        streaming_prompt_mode: str = "standard",
        whisper_padding_mask: bool = False,
        whisper_left_context_ms: int = -1,
        whisper_do_normalize: bool = False,
        explicit_end_of_speech: bool = False,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if streaming_prompt_mode not in STREAMING_PROMPT_MODES:
            raise ValueError(
                f"streaming_prompt_mode must be one of {STREAMING_PROMPT_MODES}, "
                f"got {streaming_prompt_mode!r}"
            )
        self.speech_encoder = speech_encoder
        self.feature_extractor = feature_extractor
        self.speech_adapter = speech_adapter
        self.llm = llm
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.frame_rate_hz = frame_rate_hz
        self.streaming_prompt_mode = streaming_prompt_mode
        if whisper_left_context_ms < -1:
            raise ValueError("whisper_left_context_ms must be -1 or non-negative")
        self.whisper_padding_mask = whisper_padding_mask
        self.whisper_left_context_ms = whisper_left_context_ms
        self.whisper_do_normalize = whisper_do_normalize
        self.explicit_end_of_speech = explicit_end_of_speech
        self.samples_per_frame = sample_rate // frame_rate_hz  # 320 samples = 20ms
        self.device = device
        self.dtype = dtype

        # Cache special dialogue token embeddings matching Qwen3 / SimulSense format
        self._eos_token_id = int(
            getattr(tokenizer, "eos_token_id", None)
            or getattr(getattr(llm, "config", None), "eos_token_id", 151645)
        )
        self._im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if self._im_end_id is None or self._im_end_id < 0:
            self._im_end_id = self._eos_token_id
        self._stop_token_ids = list({int(self._eos_token_id), int(self._im_end_id)})

    @property
    def embed_tokens(self) -> nn.Embedding:
        return self.llm.get_input_embeddings()

    def _encode_text_embeds(self, text: str) -> torch.Tensor:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            dim = self.embed_tokens.weight.shape[-1]
            return torch.empty((1, 0, dim), device=self.device, dtype=self.dtype)
        t = torch.tensor([ids], dtype=torch.long, device=self.device)
        return self.embed_tokens(t).to(dtype=self.dtype)

    def _encode_ids_embeds(self, token_ids: Sequence[int]) -> torch.Tensor:
        if not token_ids:
            dim = self.embed_tokens.weight.shape[-1]
            return torch.empty((1, 0, dim), device=self.device, dtype=self.dtype)
        t = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        return self.embed_tokens(t).to(dtype=self.dtype)

    def _chat_template_ids(self, messages: Sequence[dict[str, str]], *, add_generation_prompt: bool) -> List[int]:
        token_ids = self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().reshape(-1).tolist()
        elif token_ids and isinstance(token_ids[0], list):
            if len(token_ids) != 1:
                raise ValueError("Expected one rendered SimulSense chat prompt.")
            token_ids = token_ids[0]
        return [int(token_id) for token_id in token_ids]

    def _streaming_system_prompt_embeds(self, tgt_lang: str) -> torch.Tensor:
        _ = tgt_lang
        token_ids = self._chat_template_ids(
            [{"role": "system", "content": SIMULSENSE_SYSTEM_PROMPT}],
            add_generation_prompt=False,
        )
        return self._encode_ids_embeds(token_ids)

    def _streaming_user_audio_prompt_embeds(
        self, tgt_lang: str, *, is_final_turn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lang_name = LANG_NAME_MAP.get(tgt_lang.lower(), tgt_lang)
        if self.streaming_prompt_mode == "new_speech_only":
            instruction = (
                f"Please translate only the newly supplied English speech segment into {lang_name}; "
                "do not repeat earlier speech.\n"
            )
        else:
            instruction = f"Please provide {lang_name} translation for the following English speech:\n"
        user_message = {
            "role": "user",
            "content": (
                instruction + "<|audio_start|><|audio_here|><|audio_end|>"
                + ("\n[END_OF_SPEECH]" if self.explicit_end_of_speech and is_final_turn else "")
            ),
        }
        placeholder_system = [{"role": "system", "content": "SYS_PLACEHOLDER"}]
        system_prefix = self._chat_template_ids(placeholder_system, add_generation_prompt=False)
        full_prompt = self._chat_template_ids(
            placeholder_system + [user_message],
            add_generation_prompt=True,
        )
        if full_prompt[: len(system_prefix)] != system_prefix:
            raise ValueError("SimulSense user prompt is not a suffix of the rendered chat template.")
        token_ids = full_prompt[len(system_prefix) :]
        audio_here_id = self.tokenizer.convert_tokens_to_ids("<|audio_here|>")
        audio_positions = [index for index, token_id in enumerate(token_ids) if token_id == audio_here_id]
        if len(audio_positions) != 1:
            raise ValueError("SimulSense streaming user prompt must contain one <|audio_here|> token.")
        audio_position = audio_positions[0]
        return (
            self._encode_ids_embeds(token_ids[:audio_position]),
            self._encode_ids_embeds(token_ids[audio_position + 1 :]),
        )

    def encode_speech_with_raw_states(
        self,
        context_wav: np.ndarray,
        cur_samples: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode acoustic context ONCE via Whisper encoder, slicing the last `cur_samples`.

        Returns:
            raw_whisper_states: `[1, S, D_whisper]` (feed directly to `WordCompletenessProbe`)
            adapted_speech_embeds: `[1, S, D_llm]` (feed directly to Qwen3)
        """
        wav = np.asarray(context_wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        total_samples = len(wav)
        if total_samples == 0 or cur_samples <= 0:
            self.last_speech_slice = None
            d_w = int(getattr(self.speech_encoder.config, "d_model", 1280))
            d_l = int(self.embed_tokens.weight.shape[-1])
            return (
                torch.empty((1, 0, d_w), device=self.device, dtype=self.dtype),
                torch.empty((1, 0, d_l), device=self.device, dtype=self.dtype),
            )

        # Whisper expects up to 30s (480,000 samples); keep the most recent 30s context
        max_samples = self.sample_rate * 30
        if self.whisper_left_context_ms >= 0:
            left_samples = int(round(self.sample_rate * self.whisper_left_context_ms / 1000.0))
            max_samples = min(max_samples, cur_samples + left_samples)
        if total_samples > max_samples:
            # Move only the left edge. A fractional final frame must not shift
            # the absolute Whisper grid or remove the new tail samples.
            start = total_samples - max_samples
            if max_samples == self.sample_rate * 30:
                spf = self.samples_per_frame
                start = (start + spf - 1) // spf * spf
                if start > total_samples - cur_samples:
                    raise ValueError("Pending audio exceeds the aligned Whisper window")
            wav = wav[start:]
            total_samples = len(wav)
        cur_samples = min(cur_samples, total_samples)

        feature_kwargs = {}
        if self.whisper_padding_mask:
            feature_kwargs["return_attention_mask"] = True
        if self.whisper_do_normalize:
            feature_kwargs["do_normalize"] = True
        feats = self.feature_extractor(
            wav,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            **feature_kwargs,
        )
        input_features = feats.input_features.to(device=self.device, dtype=self.dtype)

        mask_context = nullcontext()
        if self.whisper_padding_mask:
            feature_mask = feats.attention_mask.to(device=self.device)
            mask_context = _whisper_encoder_padding_mask(self.speech_encoder, feature_mask, self.dtype)
        with torch.no_grad(), mask_context, autocast_context(self.device, self.dtype):
            enc_out = self.speech_encoder(input_features=input_features)
            hidden = enc_out.last_hidden_state  # [1, 1500, D_whisper]

        total_frames = max(1, min(hidden.shape[1], int(round(total_samples / self.samples_per_frame))))
        # Use a common frame origin for both bounds. Rounding two durations
        # separately shifts odd carried counts by one at half-frame tails.
        left_samples = total_samples - cur_samples
        start_f = min(hidden.shape[1] - 1, int(round(left_samples / self.samples_per_frame)))
        total_frames = max(total_frames, start_f + 1)
        raw_slice = hidden[:, start_f:total_frames, :].contiguous()
        self.last_speech_slice = {
            "encoder_start_sample": len(context_wav) - total_samples,
            "raw_start_frame": start_f,
            "raw_end_frame": total_frames,
        }

        with autocast_context(self.device, self.dtype):
            adapted = self.speech_adapter(raw_slice)

        return raw_slice, adapted.to(dtype=self.dtype)

    @torch.inference_mode()
    def _append_embeds_to_state(
        self,
        state: StreamingKVState,
        embeds: torch.Tensor,
    ) -> None:
        if embeds.shape[1] == 0:
            return
        with autocast_context(self.device, self.dtype):
            out = self.llm(
                inputs_embeds=embeds,
                past_key_values=state.past_key_values,
                use_cache=True,
                return_dict=True,
            )
        state.past_key_values = out.past_key_values

    @torch.inference_mode()
    def init_streaming_state(self, tgt_lang: str) -> StreamingKVState:
        """Initialize the persistent Raw-KV cache with the system prompt."""
        state = StreamingKVState(tgt_lang=tgt_lang.lower())
        sys_embeds = self._streaming_system_prompt_embeds(tgt_lang)
        self._append_embeds_to_state(state, sys_embeds)
        state.system_cache_len = int(sys_embeds.shape[1])
        return state

    @torch.inference_mode()
    def draft_turn(
        self,
        state: StreamingKVState,
        adapted_speech_embeds: torch.Tensor,
        *,
        observer: Optional[FastDOAObserver] = None,
        max_new_tokens: int = 48,
        is_final_turn: bool = False,
        temperature: float = 0.0,
        source_frame_start: int | None = None,
        recover_empty: bool = False,
        body_recovery=None,
        recovery_stop_ceiling: float = .50,
        recovery_candidate_floor: float = .05,
    ) -> DraftTurnOutput:
        """Run a non-mutating draft decode turn with native SDPA Fast-DOA observation."""
        if recover_empty and (not 0 <= recovery_stop_ceiling <= 1
                              or not 0 <= recovery_candidate_floor <= 1):
            raise ValueError("EOS recovery thresholds must be in [0, 1]")
        S = int(adapted_speech_embeds.shape[1])
        user_prefix, assistant_prefix = self._streaming_user_audio_prompt_embeds(
            state.tgt_lang, is_final_turn=is_final_turn,
        )
        if state.turn_is_open:
            user_prefix = user_prefix[:, :0]
        turn_prompt = torch.cat([user_prefix, adapted_speech_embeds, assistant_prefix], dim=1)

        past_len = (
            int(state.past_key_values.get_seq_length())
            if state.past_key_values is not None
            else 0
        )
        audio_start = past_len + int(user_prefix.shape[1])
        audio_end = audio_start + S

        working_kv = _clone_dynamic_cache(state.past_key_values)

        has_source_map_observer = observer is not None and hasattr(observer, "collect_draft_readback")
        if observer is not None and S > 0:
            if has_source_map_observer:
                spans = []
                for span in state.turn_spans:
                    frames = span.source_frame_span
                    if frames is None or span.audio_span[1]-span.audio_span[0] != frames[1]-frames[0]:
                        continue
                    spans.append(dict(
                        kv_start=span.audio_span[0],kv_end=span.audio_span[1],
                        source_start_frame=frames[0],source_end_frame=frames[1],
                        turn_index=(state.turn_index-1 if span.source_turn_index is None else span.source_turn_index),
                        version=(state.turn_index-1 if span.source_version is None else span.source_version),
                    ))
                spans.append(dict(kv_start=audio_start,kv_end=audio_end,
                                  source_start_frame=source_frame_start,
                                  source_end_frame=(None if source_frame_start is None else source_frame_start+S),
                                  turn_index=state.turn_index,version=state.turn_index))
                observer.start_turn(audio_start_pos=audio_start,audio_end_pos=audio_end,
                                    audio_spans=spans)
            else:
                observer.start_turn(audio_start_pos=audio_start,audio_end_pos=audio_end)

        # Prefill + autoregressive decoding under `fast_doa_observer_context(observer)`:
        # - Prefill's last query position predicts `draft_ids[0]`, so its Q/K slice is row 0.
        # - Decoding step `t` (feeding `draft_ids[t]`) predicts `draft_ids[t+1]`, giving row `t+1`.
        draft_ids: List[int] = []
        draft_probs: List[float] = []
        hit_eos = False
        initial_stop_overridden = False
        recovery_body_mass = None

        with fast_doa_observer_context(observer):
            with autocast_context(self.device, self.dtype):
                prefill_out = self.llm(
                    inputs_embeds=turn_prompt,
                    past_key_values=working_kv,
                    use_cache=True,
                    return_dict=True,
                )
                working_kv = prefill_out.past_key_values
                next_logits = prefill_out.logits[:, -1, :]  # [1, V]
                first_step_stop_prob = torch.softmax(next_logits.float(),dim=-1)[
                    0,list(self._stop_token_ids)].sum()

            for _step in range(max_new_tokens):
                probs = torch.softmax(next_logits.float(), dim=-1)
                if temperature > 1e-6:
                    scaled = torch.softmax((next_logits / temperature).float(), dim=-1)
                    next_id = int(torch.multinomial(scaled, num_samples=1).item())
                else:
                    next_id = int(torch.argmax(next_logits, dim=-1).item())
                # Only reconsider an actual first-step stop. Keep the original
                # probability for the truncation policy and subsequent EOS intact.
                if (_step == 0 and body_recovery is not None and not is_final_turn
                        and temperature <= 1e-6 and next_id in self._stop_token_ids):
                    choice, recovery_body_mass = body_recovery.choose(probs[0], first_step_stop_prob.item())
                    if choice is not None:
                        next_id = choice
                        initial_stop_overridden = True
                elif (_step == 0 and recover_empty and not is_final_turn and temperature <= 1e-6
                        and next_id in self._stop_token_ids
                        and first_step_stop_prob.item() <= recovery_stop_ceiling):
                    excluded = set(self._stop_token_ids) | set(getattr(self.tokenizer, "all_special_ids", ()))
                    for candidate in probs[0].topk(min(16, probs.shape[1])).indices.tolist():
                        if candidate in excluded:
                            continue
                        if probs[0, candidate].item() < recovery_candidate_floor:
                            break
                        text = self.tokenizer.decode([candidate], skip_special_tokens=True)
                        if text.strip() and "�" not in text:
                            next_id = candidate
                            initial_stop_overridden = True
                            break
                tok_prob = float(probs[0, next_id].item())

                if next_id in self._stop_token_ids:
                    hit_eos = True
                    break

                draft_ids.append(next_id)
                draft_probs.append(tok_prob)

                next_emb = self._encode_ids_embeds([next_id])
                with autocast_context(self.device, self.dtype):
                    step_out = self.llm(
                        inputs_embeds=next_emb,
                        past_key_values=working_kv,
                        use_cache=True,
                        return_dict=True,
                    )
                working_kv = step_out.past_key_values
                next_logits = step_out.logits[:, -1, :]

        if observer is not None:
            observer.stop_turn()

        if is_final_turn:
            stop_reason = (
                GenerationStopReason.EOS if hit_eos else GenerationStopReason.END_OF_STREAM
            )
        elif hit_eos:
            stop_reason = GenerationStopReason.EOS
        else:
            stop_reason = GenerationStopReason.MAX_TOKENS

        readback=per_head_readback=None
        audio_column_map=[]
        observer_abstain=False
        if observer is not None and S > 0 and has_source_map_observer:
            readback,per_head_readback,audio_column_map=observer.collect_draft_readback(len(draft_ids))
            observer_abstain=bool(observer.observer_abstain)
            attn_matrix=(None if observer_abstain else
                         observer.collect_draft_to_audio_attention(len(draft_ids)))
            observer_abstain=bool(observer.observer_abstain)
            if observer_abstain:
                readback=per_head_readback=None
        elif observer is not None and S > 0:
            attn_matrix=observer.collect_draft_to_audio_attention(len(draft_ids))
        else:
            attn_matrix=None
        draft_text = self.tokenizer.decode(draft_ids, skip_special_tokens=True)

        return DraftTurnOutput(
            draft_token_ids=draft_ids,
            draft_token_probs=draft_probs,
            draft_text=draft_text,
            stop_reason=stop_reason,
            draft_to_audio_attn=attn_matrix,
            num_audio_frames_in_turn=S,
            first_step_stop_prob=float(first_step_stop_prob.item()),
            sampling_temperature=float(temperature),
            draft_to_audio_readback=readback,
            per_head_readback=per_head_readback,
            audio_column_map=audio_column_map,
            observer_abstain=observer_abstain,
            initial_stop_overridden=initial_stop_overridden,
            recovery_body_mass=recovery_body_mass,
        )

    @torch.inference_mode()
    def commit_turn(
        self,
        state: StreamingKVState,
        adapted_speech_embeds: torch.Tensor,
        accepted_token_ids: Sequence[int],
        *,
        keep_audio_frames: int,
        max_kv_len: Optional[int] = None,
        min_recent_audio_frames: int = 100,
        is_final_turn: bool = False,
        audio_source_start_sample: int | None = None,
        samples_per_frame: int = 320,
        open_empty: bool = False,
        max_open_empty_turns: int = 8,
        physical_final: bool | None = None,
    ) -> None:
        """Commit ONLY `[0, keep_audio_frames)` + `accepted_token_ids` to persistent Raw-KV.

        Retained tail frames `[keep_audio_frames, S)` are NOT committed here; they stay
        in the caller's audio buffer and will be prepended to the next chunk.
        """
        S = int(adapted_speech_embeds.shape[1])
        keep_f = max(0, min(int(keep_audio_frames), S))
        accepted = list(accepted_token_ids)

        from stage01.open_empty import transition
        final = is_final_turn if physical_final is None else physical_final
        action = transition(open_empty=open_empty, max_open_empty_turns=max_open_empty_turns,
                            open_streak=state.open_streak, turn_is_open=state.turn_is_open,
                            is_final_turn=final, is_empty_turn=not accepted)
        if open_empty and final and keep_f != S:
            raise ValueError("The last physical turn must drain the entire slice")
        if open_empty or state.turn_is_open or keep_f > 0 or accepted:
            turn_start = (
                int(state.past_key_values.get_seq_length())
                if state.past_key_values is not None
                else 0
            )
            user_prefix, assistant_prefix = self._streaming_user_audio_prompt_embeds(
                state.tgt_lang, is_final_turn=is_final_turn,
            )
            if action.write_prefix:
                self._append_embeds_to_state(state, user_prefix)
            audio_start = int(state.past_key_values.get_seq_length())
            if keep_f > 0:
                self._append_embeds_to_state(state, adapted_speech_embeds[:, :keep_f, :])
                state.total_committed_audio_frames += keep_f
            audio_end = int(state.past_key_values.get_seq_length())

            text_start = audio_end
            if not action.stay_open:
                self._append_embeds_to_state(state, assistant_prefix)
                text_start = int(state.past_key_values.get_seq_length())
                if accepted:
                    self._append_embeds_to_state(state, self._encode_ids_embeds(accepted))
                    state.total_committed_text_tokens += len(accepted)
                    state.committed_token_ids.extend(accepted)
                turn_end = self._encode_text_embeds("<|im_end|>\n")
                self._append_embeds_to_state(state, turn_end)
            text_end = int(state.past_key_values.get_seq_length())

            state.turn_spans.append(
                TurnKVSpan(
                    turn_start=turn_start,
                    audio_span=(audio_start, audio_end),
                    text_span=(text_start, text_end),
                    source_frame_span=(
                        None if audio_source_start_sample is None else
                        (audio_source_start_sample//samples_per_frame,
                         audio_source_start_sample//samples_per_frame+keep_f)
                    ),
                    source_turn_index=state.turn_index,
                    source_version=state.turn_index,
                )
            )

        state.turn_is_open = action.next_turn_is_open
        state.open_streak = action.next_open_streak
        state.turn_index += 1

        # Optional asymmetric Raw-KV pruning (drop oldest audio frames, keep translated text!)
        cur_kv_len = (
            int(state.past_key_values.get_seq_length())
            if state.past_key_values is not None
            else 0
        )
        if (
            max_kv_len is not None
            and max_kv_len > 0
            and state.past_key_values is not None
            and cur_kv_len > max_kv_len
        ):
            state.past_key_values, state.turn_spans = (
                prune_raw_kv_audio_drop_text_keep(
                    past_key_values=state.past_key_values,
                    system_cache_len=state.system_cache_len,
                    turn_spans=state.turn_spans,
                    keep_recent_audio_turns=max(1, min_recent_audio_frames // 50),
                    max_old_text_tokens=160,
                )
            )

    @classmethod
    def from_simulsense_dir(
        cls,
        *,
        whisper_path: str,
        qwen_path: str,
        simulsense_dir: str,
        device: Optional[str | int | torch.device] = None,
        attn_impl: Optional[str] = None,
        streaming_prompt_mode: str = "standard",
        whisper_padding_mask: bool = False,
        whisper_left_context_ms: int = -1,
        whisper_do_normalize: bool = False,
        multiturn_adapter_dir: Optional[str] = None,
        explicit_end_of_speech: bool = False,
        joint_sft_checkpoint: Optional[str] = None,
    ) -> "WhisperQwenSTModel":
        """Load the published SimulSense Whisper/Qwen3 projector and LoRA weights."""
        if streaming_prompt_mode not in STREAMING_PROMPT_MODES:
            raise ValueError(
                f"streaming_prompt_mode must be one of {STREAMING_PROMPT_MODES}, "
                f"got {streaming_prompt_mode!r}"
            )
        from peft import PeftModel
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            WhisperFeatureExtractor,
            WhisperModel,
        )

        dev = resolve_device(device)
        if dev.type == "npu" and dev.index is not None:
            set_local_device(dev.index)
        dt = preferred_dtype(dev)
        attn = attn_impl or preferred_attn_implementation(force_eager=False)
        sim_path = Path(simulsense_dir)
        lora_dir = sim_path / "lora_adapter" if (sim_path / "lora_adapter").is_dir() else sim_path
        lora_weights = lora_dir / "adapter_model.safetensors"
        projector_weights = sim_path / "model.pt"
        for required in (lora_dir / "adapter_config.json", lora_weights, projector_weights):
            if not required.is_file():
                raise FileNotFoundError(f"Missing required SimulSense release file: {required}")

        logger.info("Loading Whisper encoder from %s (device=%s, dtype=%s)", whisper_path, dev, dt)
        feature_extractor = WhisperFeatureExtractor.from_pretrained(whisper_path)
        whisper_full = WhisperModel.from_pretrained(whisper_path, torch_dtype=dt)
        speech_encoder = whisper_full.get_encoder().to(device=dev, dtype=dt).eval()
        del whisper_full

        logger.info("Loading Qwen3 LLM from %s (attn=%s)", qwen_path, attn)
        tokenizer = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
        llm = AutoModelForCausalLM.from_pretrained(
            qwen_path,
            torch_dtype=dt,
            attn_implementation=attn,
            trust_remote_code=True,
        )
        configure_simulsense_vocab(tokenizer, llm, lora_weights)

        logger.info("Loading SimulSense LoRA adapter from %s", lora_dir)
        llm = PeftModel.from_pretrained(
            llm.to(device=dev), str(lora_dir), torch_device=str(dev)
        )
        llm = llm.merge_and_unload().eval()
        verify_simulsense_vocab_weights(llm, lora_weights)
        if multiturn_adapter_dir is not None and joint_sft_checkpoint is not None:
            raise ValueError("Cannot combine legacy LoRA with a joint SFT checkpoint")
        if multiturn_adapter_dir is not None:
            logger.info("Loading incremental SFT adapter from %s", multiturn_adapter_dir)
            llm = PeftModel.from_pretrained(
                llm, multiturn_adapter_dir, torch_device=str(dev)
            ).merge_and_unload().eval()

        # Patch Qwen3 for Raw-KV caching + native SDPA Fast-DOA observer hook
        apply_qwen3_raw_kv_fastdoa_patch(llm)

        speech_dim = int(speech_encoder.config.d_model)
        llm_dim = int(llm.config.hidden_size)
        speech_adapter = SpeechAdapter(speech_dim=speech_dim, llm_dim=llm_dim)
        load_simulsense_projector(speech_adapter, projector_weights)
        speech_adapter = speech_adapter.to(
            device=dev, dtype=torch.float32 if explicit_end_of_speech else dt,
        ).eval()

        model = cls(
            speech_encoder=speech_encoder,
            feature_extractor=feature_extractor,
            speech_adapter=speech_adapter,
            llm=llm,
            tokenizer=tokenizer,
            streaming_prompt_mode=streaming_prompt_mode,
            whisper_padding_mask=whisper_padding_mask,
            whisper_left_context_ms=whisper_left_context_ms,
            whisper_do_normalize=whisper_do_normalize,
            explicit_end_of_speech=explicit_end_of_speech,
            device=dev,
            dtype=dt,
        ).eval().requires_grad_(False)
        if joint_sft_checkpoint is not None:
            from .joint_sft_checkpoint import load_joint_sft_checkpoint

            load_joint_sft_checkpoint(model, Path(joint_sft_checkpoint))
        return model

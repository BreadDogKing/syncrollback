"""Pure-PyTorch `Whisper-large-v3 + Qwen3-8B` Speech-LLM Backbone & `tan-ht/SimulSense` Bridge.

Why a standalone HuggingFace/PEFT implementation instead of importing `fairseq` / `fairseq2`?
- `fairseq` (0.12.2) and `fairseq2n` frequently fail C++ wheel installation on Ascend 910B `aarch64`!
- This module is 100% pure `torch` + `transformers` + `peft` + `safetensors`, while remaining
  **bit-for-bit weight and special-token compatible** with `tan-ht/SimulSense/translation/en-{zh,de,ja}`
  AND `SimPOTrans`'s unrotated Raw-KV patch (`qwen3_raw_kv.py`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors

from termgate.device_compat import (
    autocast_context,
    preferred_attn_implementation,
    preferred_dtype,
    resolve_device,
)

logger = logging.getLogger(__name__)

SPECIAL_TOKENS_LIST = [
    "<|begintarget|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_here|>",
    "<|ASR|>",
    "<|ST|>",
]

LANG_NAMES = {
    "en": "English",
    "zh": "Chinese",
    "de": "German",
    "ja": "Japanese",
    "it": "Italian",
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a professional speech translation assistant. Your task is to:\n"
    "1. Listen carefully to the audio input\n"
    "2. Translate the content into target language natually and fluently\n"
    "3. Preserve the speaker's tone, intent, and cultural nuances\n"
    "4. Handle disfluencies (um, uh, pauses) appropriately - either smooth them out or preserve them based on context\n\n"
    "Provide only the translated text without explanations unless specifically asked."
)


def enable_qwen3_raw_kv_patch() -> None:
    """Activate SimPOTrans's pure-PyTorch unrotated Raw-KV DynamicCache patch on Qwen3."""
    repo_root = Path(__file__).resolve().parents[2]
    patch_dir = repo_root / "repos" / "SimPOTrans" / "src" / "st_backbone" / "patch"
    if patch_dir.is_dir() and str(patch_dir) not in sys.path:
        sys.path.insert(0, str(patch_dir))
    from qwen3_raw_kv import patch_qwen3_raw_kv_cache  # type: ignore[import-not-found]

    patch_qwen3_raw_kv_cache()


def slice_dynamic_cache(past_key_values: Any, keep_ranges: Sequence[Tuple[int, int]]) -> Any:
    """Slice unrotated Raw-KV `DynamicCache` across arbitrary `(start, end)` token spans."""
    if past_key_values is None or not keep_ranges:
        return None
    from transformers.cache_utils import DynamicCache

    new_cache = DynamicCache()
    # Support both Transformers >=4.51 `layers` / `key_cache` layouts
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for layer_idx, (k_ten, v_ten) in enumerate(
            zip(past_key_values.key_cache, past_key_values.value_cache)
        ):
            k_cat = torch.cat([k_ten[:, :, s:e, :] for s, e in keep_ranges if e > s], dim=2)
            v_cat = torch.cat([v_ten[:, :, s:e, :] for s, e in keep_ranges if e > s], dim=2)
            new_cache.update(k_cat, v_cat, layer_idx)
        return new_cache

    if hasattr(past_key_values, "layers"):
        for layer_idx, layer in enumerate(past_key_values.layers):
            k_ten, v_ten = layer.keys, layer.values
            k_cat = torch.cat([k_ten[:, :, s:e, :] for s, e in keep_ranges if e > s], dim=2)
            v_cat = torch.cat([v_ten[:, :, s:e, :] for s, e in keep_ranges if e > s], dim=2)
            new_cache.update(k_cat, v_cat, layer_idx)
        return new_cache

    return past_key_values


def build_projector_mlp(encoder_dim: int, llm_dim: int, num_layers: int = 2) -> nn.Sequential:
    layers: List[nn.Module] = [nn.Linear(encoder_dim, llm_dim, bias=False)]
    for _ in range(1, num_layers):
        layers.append(nn.GELU())
        layers.append(nn.Linear(llm_dim, llm_dim, bias=False))
    return nn.Sequential(*layers)


class WhisperQwenSTModel(nn.Module):
    """Whisper-large-v3 + LayerNorm + 2-MLP + Qwen3-8B (LoRA) compatible with SimulSense & SimPOTrans."""

    def __init__(
        self,
        *,
        whisper_path: str = "openai/whisper-large-v3",
        llm_path: str = "Qwen/Qwen3-8B",
        src_lang: str = "en",
        tgt_lang: str = "zh",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        num_projection_layers: int = 2,
        freeze_encoder: bool = True,
        use_raw_kv: bool = True,
        device: str | torch.device = "auto",
    ) -> None:
        super().__init__()
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            WhisperFeatureExtractor,
            WhisperModel,
        )

        if use_raw_kv:
            enable_qwen3_raw_kv_patch()

        self._device = resolve_device(device)
        self._dtype = preferred_dtype(self._device)
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.freeze_encoder = bool(freeze_encoder)

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(whisper_path)
        whisper_full = WhisperModel.from_pretrained(whisper_path, torch_dtype=self._dtype)
        self.audio_encoder = whisper_full.encoder
        del whisper_full
        if self.freeze_encoder:
            self.audio_encoder.eval()
            for p in self.audio_encoder.parameters():
                p.requires_grad = False

        encoder_dim = int(self.audio_encoder.config.d_model)

        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_path, additional_special_tokens=SPECIAL_TOKENS_LIST
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_llm = AutoModelForCausalLM.from_pretrained(
            llm_path,
            torch_dtype=self._dtype,
            low_cpu_mem_usage=True,
            attn_implementation=preferred_attn_implementation(),
        )
        base_llm.resize_token_embeddings(len(self.tokenizer))
        for p in base_llm.parameters():
            p.requires_grad = False

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=int(lora_rank),
            lora_alpha=int(lora_alpha),
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj"],
        )
        self.llm = get_peft_model(base_llm, lora_cfg)

        llm_dim = int(base_llm.config.hidden_size)
        self.ln_speech = nn.LayerNorm(encoder_dim).to(dtype=self._dtype)
        self.llm_proj = build_projector_mlp(
            encoder_dim, llm_dim, num_layers=num_projection_layers
        ).to(dtype=self._dtype)

        self.audio_here_id = int(self.tokenizer.convert_tokens_to_ids("<|audio_here|>"))
        self.eos_token_id = int(self.tokenizer.eos_token_id)
        self.special_token_ids = torch.tensor(
            [int(self.tokenizer.convert_tokens_to_ids(t)) for t in SPECIAL_TOKENS_LIST],
            dtype=torch.long,
        )

        self.to(self._device)

    @property
    def device(self) -> torch.device:
        return next(self.llm_proj.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.llm_proj.parameters()).dtype

    def train(self, mode: bool = True) -> "WhisperQwenSTModel":
        super().train(mode)
        if self.freeze_encoder:
            self.audio_encoder.eval()
        return self

    def save_compact_checkpoint(self, out_path: str | Path) -> None:
        """Save compact trainable state (~95MB: LoRA + projector + LayerNorm + special token rows)."""
        from peft import get_peft_model_state_dict

        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sd: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        sd["compact_checkpoint_version"] = torch.tensor(1, dtype=torch.long)

        for k, v in get_peft_model_state_dict(self.llm).items():
            sd[f"llm_lora.{k}"] = v.detach().cpu()
        for k, v in self.llm_proj.state_dict().items():
            sd[f"llm_proj.{k}"] = v.detach().cpu()
        for k, v in self.ln_speech.state_dict().items():
            sd[f"ln_speech.{k}"] = v.detach().cpu()

        tok_ids = self.special_token_ids.to(self.device)
        in_emb = self.llm.get_input_embeddings().weight.index_select(0, tok_ids).detach().cpu()
        sd["llm_special_token_ids"] = self.special_token_ids.clone()
        sd["llm_input_embedding_rows"] = in_emb

        out_emb_mod = self.llm.get_output_embeddings()
        if out_emb_mod is not None and out_emb_mod is not self.llm.get_input_embeddings():
            sd["llm_output_embedding_rows"] = (
                out_emb_mod.weight.index_select(0, tok_ids).detach().cpu()
            )
        torch.save(sd, out_p)
        logger.info("Saved compact checkpoint (%d keys) -> %s", len(sd), out_p)

    def load_compact_or_simulsense_checkpoint(self, ckpt_path_or_dir: str | Path) -> None:
        """Seamlessly load EITHER a compact `model.pt` OR a `tan-ht/SimulSense/translation/en-*` dir."""
        from peft import set_peft_model_state_dict

        p = Path(ckpt_path_or_dir)
        if p.is_dir() and (p / "adapter_model.safetensors").is_file():
            # Direct load from `tan-ht/SimulSense/translation/en-{zh,de,ja}/`!
            adapter_sd = load_safetensors(str(p / "adapter_model.safetensors"), device="cpu")
            set_peft_model_state_dict(self.llm, adapter_sd)

            pt_files = sorted(p.glob("*.pt"))
            if not pt_files:
                raise FileNotFoundError(f"No .pt projector file found in SimulSense dir {p}")
            raw_pt = torch.load(pt_files[0], map_location="cpu", weights_only=False)
            model_sd = raw_pt.get("model", raw_pt)
            self._load_projector_and_ln_from_dict(model_sd)
            logger.info("Loaded SimulSense pretrained weights directly from %s", p)
            return

        pt_file = p / "model.pt" if p.is_dir() else p
        if not pt_file.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {pt_file}")

        raw = torch.load(pt_file, map_location="cpu", weights_only=False)
        sd = raw.get("model", raw) if isinstance(raw, dict) and "compact_checkpoint_version" not in raw else raw

        if "compact_checkpoint_version" in sd:
            lora_sd = {k[len("llm_lora.") :]: v for k, v in sd.items() if k.startswith("llm_lora.")}
            if lora_sd:
                set_peft_model_state_dict(self.llm, lora_sd)
            proj_sd = {k[len("llm_proj.") :]: v for k, v in sd.items() if k.startswith("llm_proj.")}
            ln_sd = {k[len("ln_speech.") :]: v for k, v in sd.items() if k.startswith("ln_speech.")}
            self.llm_proj.load_state_dict(proj_sd, strict=True)
            self.ln_speech.load_state_dict(ln_sd, strict=True)

            if "llm_special_token_ids" in sd and "llm_input_embedding_rows" in sd:
                t_ids = sd["llm_special_token_ids"].to(self.device)
                with torch.no_grad():
                    in_w = self.llm.get_input_embeddings().weight
                    in_w.index_copy_(0, t_ids, sd["llm_input_embedding_rows"].to(in_w.device, in_w.dtype))
                    out_mod = self.llm.get_output_embeddings()
                    if out_mod is not None and "llm_output_embedding_rows" in sd:
                        out_w = out_mod.weight
                        out_w.index_copy_(
                            0, t_ids, sd["llm_output_embedding_rows"].to(out_w.device, out_w.dtype)
                        )
            logger.info("Loaded compact ST checkpoint from %s", pt_file)
        else:
            self._load_projector_and_ln_from_dict(sd)
            logger.info("Loaded legacy projector checkpoint from %s", pt_file)

        self.to(self._device)

    def _load_projector_and_ln_from_dict(self, model_sd: Dict[str, torch.Tensor]) -> None:
        proj_sd: Dict[str, torch.Tensor] = {}
        ln_sd: Dict[str, torch.Tensor] = {}
        for k, v in model_sd.items():
            clean_k = k[len("module.") :] if k.startswith("module.") else k
            if clean_k.startswith("llm_proj."):
                proj_sd[clean_k[len("llm_proj.") :]] = v
            elif clean_k.startswith("ln_speech."):
                ln_sd[clean_k[len("ln_speech.") :]] = v
        if not proj_sd or not ln_sd:
            raise ValueError(
                f"Could not locate `llm_proj.*` / `ln_speech.*` in checkpoint keys: {list(model_sd.keys())[:10]}"
            )
        self.llm_proj.load_state_dict(proj_sd, strict=True)
        self.ln_speech.load_state_dict(ln_sd, strict=True)

    def encode_speech_window(
        self,
        context_waveform: np.ndarray,
        new_chunk_samples: int,
        *,
        max_encoder_window_sec: float = 12.0,
    ) -> torch.Tensor:
        """Encode bounded sliding audio context (`O(1)` encoder cost) and slice current chunk frames."""
        max_ctx_samples = int(round(max_encoder_window_sec * 16000))
        if len(context_waveform) > max_ctx_samples:
            context_waveform = context_waveform[-max_ctx_samples:]
        new_chunk_samples = min(len(context_waveform), max(400, int(new_chunk_samples)))

        feat = self.feature_extractor(
            context_waveform,
            sampling_rate=16000,
            return_attention_mask=True,
            do_normalize=True,
            return_tensors="pt",
        )
        input_features = feat["input_features"].to(device=self.device, dtype=self.dtype)
        pad_mask = feat["attention_mask"].to(device=self.device)
        t_enc = pad_mask.shape[-1] // 2
        down_mask = pad_mask.view(1, t_enc, 2).max(dim=-1).values
        actual_len = max(1, int(down_mask.sum(dim=-1).max().item()))

        with torch.no_grad() if self.freeze_encoder else autocast_context(self.device, self.dtype):
            enc_out = self.audio_encoder(
                input_features=input_features,
                attention_mask=pad_mask,
                return_dict=True,
            ).last_hidden_state[:, :actual_len, :]

        # Whisper hop_length=160, conv subsample=2 -> 320 samples per encoder frame (20ms/frame)
        cur_frames = max(1, min(actual_len, (new_chunk_samples + 319) // 320))
        sliced_enc = enc_out[:, -cur_frames:, :]

        with autocast_context(self.device, self.dtype):
            adapted = self.llm_proj(self.ln_speech(sliced_enc.to(self.dtype)))
        return adapted.to(self.llm.get_input_embeddings().weight.dtype)

    def build_system_embeds(self, extra_system_suffix: str = "") -> torch.Tensor:
        sys_content = DEFAULT_SYSTEM_PROMPT
        if extra_system_suffix:
            sys_content = f"{sys_content}\n\n{extra_system_suffix}"
        msgs = [{"role": "system", "content": sys_content}]
        sys_str = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        ids = self.tokenizer(sys_str, return_tensors="pt", add_special_tokens=False).input_ids.to(
            self.device
        )
        return self.llm.get_input_embeddings()(ids)

    def build_user_turn_embeds(
        self,
        speech_embeds: torch.Tensor,
        *,
        term_map_str: str = "",
    ) -> torch.Tensor:
        """Wrap `speech_embeds` into the SimulSense/Qwen3 user turn template + optional `term_map`."""
        s_name = LANG_NAMES.get(self.src_lang.lower(), self.src_lang)
        t_name = LANG_NAMES.get(self.tgt_lang.lower(), self.tgt_lang)
        u_text = (
            f"Please provide {t_name} translation for the following {s_name} speech:\n"
            f"<|audio_start|><|audio_here|><|audio_end|>"
        )
        if term_map_str.strip():
            u_text += f"\nUse the following terminology translations when spoken in the audio:\n{term_map_str.strip()}"

        # Render only user + generation prompt (strip default system block added by template)
        dummy_sys = [{"role": "system", "content": "SYS_PLACEHOLDER"}]
        prefix_str = self.tokenizer.apply_chat_template(
            dummy_sys, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        full_str = self.tokenizer.apply_chat_template(
            dummy_sys + [{"role": "user", "content": u_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        turn_str = full_str[len(prefix_str) :] if full_str.startswith(prefix_str) else full_str
        ids = self.tokenizer(turn_str, return_tensors="pt", add_special_tokens=False).input_ids.to(
            self.device
        )

        pos = (ids[0] == self.audio_here_id).nonzero(as_tuple=True)[0]
        if pos.numel() == 0:
            raise RuntimeError("`<|audio_here|>` placeholder missing from rendered turn prompt.")
        idx = int(pos[0].item())
        emb_layer = self.llm.get_input_embeddings()
        before = emb_layer(ids[:, :idx])
        after = emb_layer(ids[:, idx + 1 :])
        return torch.cat([before, speech_embeds, after], dim=1)


def convert_simulsense_dir_to_compact_pt(
    simulsense_lang_dir: str | Path,
    output_pt: str | Path,
    *,
    whisper_path: str = "openai/whisper-large-v3",
    llm_path: str = "Qwen/Qwen3-8B",
    src_lang: str = "en",
    tgt_lang: str = "zh",
) -> None:
    """Convert `tan-ht/SimulSense/translation/en-{zh,de,ja}` into compact `model.pt` on CPU/NPU."""
    model = WhisperQwenSTModel(
        whisper_path=whisper_path,
        llm_path=llm_path,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        use_raw_kv=False,
        device="cpu",
    )
    model.load_compact_or_simulsense_checkpoint(simulsense_lang_dir)
    model.save_compact_checkpoint(output_pt)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Convert public `tan-ht/SimulSense/translation/en-*` weights to compact `model.pt`."
    )
    parser.add_argument("--simulsense-dir", required=True, help="Path to translation/en-{zh,de,ja}")
    parser.add_argument("--output-pt", required=True, help="Destination compact model.pt")
    parser.add_argument("--whisper-path", default="openai/whisper-large-v3")
    parser.add_argument("--llm-path", default="Qwen/Qwen3-8B")
    parser.add_argument("--src-lang", default="en")
    parser.add_argument("--tgt-lang", required=True, choices=["zh", "de", "ja"])
    args = parser.parse_args()
    convert_simulsense_dir_to_compact_pt(
        args.simulsense_dir,
        args.output_pt,
        whisper_path=args.whisper_path,
        llm_path=args.llm_path,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
    )


if __name__ == "__main__":
    main()

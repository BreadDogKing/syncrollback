"""Strict, weights-only joint LoRA and speech adapter export for 960 ms SFT v2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FILES = ("lora/adapter_config.json", "lora/adapter_model.safetensors", "speech_adapter.safetensors")
PROTOCOL = {
    "streaming_prompt_mode": "standard",
    "whisper_left_context_ms": 15000,
    "whisper_do_normalize": True,
    "whisper_padding_mask": False,
    "explicit_end_of_speech": True,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_protocol(model: Any) -> None:
    if any(getattr(model, key) != value for key, value in PROTOCOL.items()):
        raise ValueError(f"Joint SFT v2 checkpoint requires protocol {PROTOCOL}")


def save_joint_sft_checkpoint(model: Any, path: Path, *, step: int, manifest_sha256: str) -> dict:
    from safetensors.torch import save_file

    _check_protocol(model)
    path.mkdir()
    model.llm.save_pretrained(path / "lora", save_embedding_layers=False)
    save_file({key: value.detach().cpu().contiguous() for key, value in model.speech_adapter.state_dict().items()},
              path / "speech_adapter.safetensors")
    metadata = {
        "format": "joint_sft_v2", "weights_only": True, "optimizer_step": step,
        "train_manifest_sha256": manifest_sha256, "protocol": PROTOCOL,
        "files_sha256": {name: sha256(path / name) for name in FILES},
    }
    with (path / "checkpoint.json").open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return metadata


def _check_state(expected: dict, saved: dict, label: str) -> None:
    if set(expected) != set(saved):
        raise ValueError(f"{label} keys mismatch: {sorted(set(expected) ^ set(saved))}")
    for key, tensor in expected.items():
        value = saved[key]
        if tensor.shape != value.shape or tensor.dtype != value.dtype or not torch.isfinite(value).all():
            raise ValueError(f"{label} invalid tensor: {key}")


def load_joint_sft_checkpoint(model: Any, path: Path) -> dict:
    """Load the exact training representation; do not round LoRA into base weights."""
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    _check_protocol(model)
    metadata = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    if (metadata["format"] != "joint_sft_v2" or metadata["protocol"] != PROTOCOL
            or metadata["weights_only"] is not True or set(metadata["files_sha256"]) != set(FILES)):
        raise ValueError("Invalid joint SFT v2 checkpoint metadata")
    for name, digest in metadata["files_sha256"].items():
        if sha256(path / name) != digest:
            raise ValueError(f"Joint SFT v2 checkpoint SHA-256 mismatch: {name}")
    speech = load_file(path / "speech_adapter.safetensors")
    _check_state(model.speech_adapter.state_dict(), speech, "speech_adapter")
    config = LoraConfig.from_pretrained(path / "lora")
    if (config.r, config.lora_alpha, config.lora_dropout, config.bias, config.task_type) != (16, 32, 0.0, "none", "CAUSAL_LM") or (
            set(config.target_modules) != set(LORA_TARGETS) or config.modules_to_save
            or getattr(config, "rank_pattern", None) or getattr(config, "alpha_pattern", None)
            or getattr(config, "use_dora", False) or getattr(config, "use_rslora", False)):
        raise ValueError("Unexpected v2 LoRA configuration")
    llm = get_peft_model(model.llm, config)
    lora = load_file(path / "lora/adapter_model.safetensors")
    _check_state(get_peft_model_state_dict(llm, save_embedding_layers=False), lora, "LoRA")
    if set_peft_model_state_dict(llm, lora).unexpected_keys:
        raise ValueError("Unexpected joint SFT v2 LoRA keys")
    loaded = get_peft_model_state_dict(llm, save_embedding_layers=False)
    if not all(torch.equal(loaded[key].detach().cpu(), tensor) for key, tensor in lora.items()):
        raise ValueError("Joint SFT v2 LoRA load changed tensor values")
    model.llm = llm
    model.speech_adapter.load_state_dict(speech, strict=True)
    model.eval().requires_grad_(False)
    return metadata

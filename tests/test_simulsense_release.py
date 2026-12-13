import argparse
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import proposed_modules.backbone_simulsense as backbone
from proposed_modules.backbone_simulsense import (
    SIMULSENSE_SPECIAL_TOKENS,
    SpeechAdapter,
    configure_simulsense_vocab,
    load_simulsense_projector,
)


def test_registers_release_tokens_before_resizing_both_matrices(tmp_path):
    class Tokenizer:
        def add_special_tokens(self, tokens):
            self.tokens = tokens["additional_special_tokens"]

        def __len__(self):
            return 10 + len(self.tokens)

        def convert_tokens_to_ids(self, tokens):
            return [10 + self.tokens.index(token) for token in tokens]

    class LanguageModel:
        def resize_token_embeddings(self, size):
            self.input = nn.Embedding(size, 8)
            self.output = nn.Linear(8, size, bias=False)

        def get_input_embeddings(self):
            return self.input

        def get_output_embeddings(self):
            return self.output

    weights = tmp_path / "adapter_model.safetensors"
    save_file(
        {
            "base_model.model.model.embed_tokens.weight": torch.zeros(16, 8),
            "base_model.model.lm_head.weight": torch.zeros(16, 8),
        },
        str(weights),
    )
    tokenizer = Tokenizer()
    model = LanguageModel()
    configure_simulsense_vocab(tokenizer, model, weights)
    assert tokenizer.tokens == list(SIMULSENSE_SPECIAL_TOKENS)
    assert model.input.weight.shape == model.output.weight.shape == (16, 8)

    save_file({"base_model.model.lm_head.weight": torch.zeros(17, 8)}, str(weights))
    with pytest.raises(ValueError, match="embed_tokens"):
        configure_simulsense_vocab(tokenizer, model, weights)


def test_loads_all_four_nested_publisher_projector_tensors(tmp_path):
    weights = tmp_path / "model.pt"
    source = {
        "ln_speech.weight": torch.full((4,), 2.0),
        "ln_speech.bias": torch.full((4,), 3.0),
        "llm_proj.0.weight": torch.full((8, 4), 4.0),
        "llm_proj.2.weight": torch.full((8, 8), 5.0),
    }
    if not hasattr(torch.serialization, "safe_globals"):
        args = None
    else:
        args = argparse.Namespace(num_projection_layers=2)
    torch.save({"cfg": {"model": args}, "model": source}, weights)
    adapter = SpeechAdapter(speech_dim=4, llm_dim=8)
    assert adapter.proj1.bias is adapter.proj2.bias is None
    load_simulsense_projector(adapter, weights)
    torch.testing.assert_close(adapter.ln.weight, source["ln_speech.weight"])
    torch.testing.assert_close(adapter.ln.bias, source["ln_speech.bias"])
    torch.testing.assert_close(adapter.proj1.weight, source["llm_proj.0.weight"])
    torch.testing.assert_close(adapter.proj2.weight, source["llm_proj.2.weight"])

    torch.save({"model": {key: value for key, value in source.items() if key != "llm_proj.2.weight"}}, weights)
    with pytest.raises(ValueError, match=r"llm_proj\.2\.weight"):
        load_simulsense_projector(adapter, weights)


def test_binds_selected_accelerator_before_loading_lora_adapter(tmp_path, monkeypatch):
    events = []
    simulsense_dir = tmp_path / "simulsense"
    simulsense_dir.mkdir()
    for filename in ("adapter_config.json", "adapter_model.safetensors", "model.pt"):
        (simulsense_dir / filename).touch()

    class FakeDevice:
        type = "npu"
        index = 2

        def __str__(self):
            return "npu:2"

    class FakeTokenizer:
        eos_token_id = 2

        def convert_tokens_to_ids(self, token):
            return 3

    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(d_model=4)

        def to(self, *args, **kwargs):
            return self

    class FakeWhisperModel:
        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return SimpleNamespace(get_encoder=lambda: FakeEncoder())

    class FakeLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8, eos_token_id=2)

        def to(self, *args, **kwargs):
            return self

        def merge_and_unload(self):
            return self

    class FakeAdapter(nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()

        def to(self, *args, **kwargs):
            return self

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, model, _adapter_path, torch_device=None):
            events.append(("load_lora", torch_device))
            return model

    transformers = ModuleType("transformers")
    transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: FakeLanguageModel()
    )
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: FakeTokenizer()
    )
    transformers.WhisperFeatureExtractor = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: object()
    )
    transformers.WhisperModel = FakeWhisperModel
    peft = ModuleType("peft")
    peft.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setattr(
        backbone, "resolve_device", lambda _device: FakeDevice()
    )
    monkeypatch.setattr(
        backbone,
        "set_local_device",
        lambda index: events.append(("bind", index)),
        raising=False,
    )
    monkeypatch.setattr(backbone, "preferred_dtype", lambda _device: torch.float32)
    monkeypatch.setattr(backbone, "preferred_attn_implementation", lambda **_kwargs: "sdpa")
    monkeypatch.setattr(backbone, "configure_simulsense_vocab", lambda *_args: None)
    monkeypatch.setattr(backbone, "verify_simulsense_vocab_weights", lambda *_args: None)
    monkeypatch.setattr(backbone, "apply_qwen3_raw_kv_fastdoa_patch", lambda *_args: None)
    monkeypatch.setattr(backbone, "SpeechAdapter", FakeAdapter)
    monkeypatch.setattr(backbone, "load_simulsense_projector", lambda *_args: None)

    backbone.WhisperQwenSTModel.from_simulsense_dir(
        whisper_path="whisper",
        qwen_path="qwen",
        simulsense_dir=str(simulsense_dir),
        device="npu:2",
    )

    assert events == [("bind", 2), ("load_lora", "npu:2")]

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from proposed_modules.backbone_simulsense import SpeechAdapter, WhisperQwenSTModel


class _FeatureExtractor:
    def __call__(self, wav, **kwargs):
        self.wav = wav.copy()
        self.kwargs = kwargs
        features = torch.arange(64, dtype=torch.float32).reshape(1, 4, 16) / 64
        mask = torch.zeros(1, 16, dtype=torch.long)
        mask[:, : min(16, (len(wav) + 159) // 160)] = 1
        return SimpleNamespace(input_features=features, attention_mask=mask)


def _model(**kwargs):
    torch.manual_seed(3)
    config = WhisperConfig(
        d_model=8,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        num_mel_bins=4,
        max_source_positions=8,
        dropout=0.0,
        attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    encoder = WhisperEncoder(config).eval()
    llm = nn.Module()
    llm.embedding = nn.Embedding(8, 8)
    llm.get_input_embeddings = lambda: llm.embedding
    return WhisperQwenSTModel(
        encoder,
        _FeatureExtractor(),
        SpeechAdapter(8, 8).eval(),
        llm,
        SimpleNamespace(eos_token_id=2, convert_tokens_to_ids=lambda _token: 2),
        **kwargs,
    )


def test_effective_whisper_padding_mask_reaches_every_encoder_layer():
    model = _model(whisper_padding_mask=True)
    observed_masks = []
    handles = [
        layer.register_forward_pre_hook(lambda _layer, args: observed_masks.append(args[1].clone()))
        for layer in model.speech_encoder.layers
    ]
    wav = np.ones(960, dtype=np.float32)
    try:
        raw, _ = model.encode_speech_with_raw_states(wav, cur_samples=640)
    finally:
        for handle in handles:
            handle.remove()
    assert raw.shape == (1, 2, 8)
    assert len(observed_masks) == 2
    for mask in observed_masks:
        assert mask.shape == (1, 1, 8, 8)
        assert torch.equal(mask[..., :3], torch.zeros(1, 1, 8, 3))
        assert torch.all(mask[..., 3:] < -1e10)
    assert all(not layer._forward_pre_hooks for layer in model.speech_encoder.layers)

    model.whisper_padding_mask = False
    unmasked, _ = model.encode_speech_with_raw_states(wav, cur_samples=640)
    assert not torch.allclose(raw, unmasked)


def test_limited_whisper_left_context_keeps_current_and_carried_audio():
    model = _model(whisper_left_context_ms=20, whisper_do_normalize=True)
    wav = np.arange(4000, dtype=np.float32)
    raw, _ = model.encode_speech_with_raw_states(wav, cur_samples=640)
    np.testing.assert_array_equal(model.feature_extractor.wav, wav[-960:])
    assert model.feature_extractor.kwargs["do_normalize"] is True
    assert raw.shape == (1, 2, 8)


def test_whisper_mask_hooks_are_removed_when_encoder_fails(monkeypatch):
    model = _model(whisper_padding_mask=True)

    def fail(*_args, **_kwargs):
        raise RuntimeError("encoder failure")

    monkeypatch.setattr(model.speech_encoder.layers[0], "forward", fail)
    with pytest.raises(RuntimeError, match="encoder failure"):
        model.encode_speech_with_raw_states(np.ones(640, dtype=np.float32), 640)
    assert all(not layer._forward_pre_hooks for layer in model.speech_encoder.layers)


@pytest.mark.parametrize("previous, carried", [(4, 1), (4, 3), (4, 0)])
def test_half_frame_tail_preserves_old_interval(previous, carried):
    model = _model(whisper_left_context_ms=15000)
    wav = np.ones(previous * 320 + 480, dtype=np.float32)
    raw, adapted = model.encode_speech_with_raw_states(wav, cur_samples=carried * 320 + 480)
    assert model.last_speech_slice["raw_start_frame"] == previous - carried
    assert raw.shape[1] == adapted.shape[1] == carried + 2


def test_ultrashort_final_without_history_does_not_replay_previous_frame():
    model = _model(whisper_left_context_ms=15000)
    raw, _ = model.encode_speech_with_raw_states(np.ones(1281, dtype=np.float32), cur_samples=1)
    assert raw.shape[1] == 1 and model.last_speech_slice["raw_start_frame"] == 4

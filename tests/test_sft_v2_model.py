import json

import numpy as np
import pytest
import torch

from proposed_modules.joint_sft_checkpoint import PROTOCOL, load_joint_sft_checkpoint, save_joint_sft_checkpoint
from stage01.train_multiturn_sft import MultiTurnLoRA, build_teacher_forced_input
from stage01.train_sft_v2 import _read_rows, _require_exact, _snapshot
from test_whisper_streaming_acoustics import _model
from test_stage01_pipeline_e2e import _build_tiny_backbone


def test_train_manifest_reader_preserves_unicode_line_separator(tmp_path):
    rows = [
        {"id": "short_tail", "natural_end": True, "source": "first\u2028second"},
        {"id": "full_chunk", "natural_end": False, "source": "third"},
    ]
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    assert _read_rows(manifest, len(rows)) == rows


def test_trainable_adapter_receives_only_new_frames_and_whisper_is_frozen():
    model = _model(whisper_left_context_ms=20, whisper_do_normalize=True)
    raw, projected = model.encode_speech_with_raw_states(np.ones(2560), 640)
    assert raw.shape[1] == projected.shape[1] == 2
    projected.square().mean().backward()
    assert all(parameter.grad is None for parameter in model.speech_encoder.parameters())
    assert any(parameter.grad.abs().sum() > 0 for parameter in model.speech_adapter.parameters())


def test_teacher_forcing_has_final_signal_and_projector_path():
    model = _build_tiny_backbone().requires_grad_(False)
    model.explicit_end_of_speech = True
    model.speech_adapter.requires_grad_(True)
    wav = np.ones(15680, dtype=np.float32)
    turns = [(15360, [5]), (len(wav), [])]
    plain, _, _ = build_teacher_forced_input(model, wav, turns, natural_end=False)
    marked, positions, _ = build_teacher_forced_input(model, wav, turns, natural_end=True)
    assert marked.shape[1] > plain.shape[1]
    assert torch.equal(plain[:, : positions[0] + 1], marked[:, : positions[0] + 1])
    marked.square().mean().backward()
    assert any(parameter.grad.abs().sum() > 0 for parameter in model.speech_adapter.parameters())


def test_draft_and_commit_build_same_final_prompt():
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    state = model.init_streaming_state("zh")
    _, speech = model.encode_speech_with_raw_states(np.ones(320, dtype=np.float32), 320)
    user, assistant = model._streaming_user_audio_prompt_embeds("zh", is_final_turn=True)
    before = state.past_key_values.get_seq_length()
    draft = model.draft_turn(state, speech, max_new_tokens=1, is_final_turn=True)
    model.commit_turn(state, speech, draft.draft_token_ids, keep_audio_frames=1, is_final_turn=True)
    close = model.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    assert state.past_key_values.get_seq_length() - before == (
        user.shape[1] + speech.shape[1] + assistant.shape[1] + len(draft.draft_token_ids) + len(close))


@pytest.mark.parametrize("resized_vocab", [False, True], ids=["original_vocab", "resized_vocab"])
def test_joint_checkpoint_exact_replay_after_update(tmp_path, monkeypatch, resized_vocab):
    def build():
        model = _build_tiny_backbone()
        if resized_vocab:
            base = tmp_path / "base_qwen"
            if not base.exists():
                model.llm.config.save_pretrained(base)
            model.llm.name_or_path = str(base)
            model.llm.resize_token_embeddings(model.llm.config.vocab_size + 1, mean_resizing=False)
        for key, value in PROTOCOL.items():
            setattr(model, key, value)
        return model

    model = build()
    trainer = MultiTurnLoRA(model, rank=16, joint_adapter=True)
    waveform = np.random.default_rng(0).normal(size=15680).astype(np.float32)
    turns = [(15360, [5]), (len(waveform), [])]
    trainable = [parameter for parameter in trainer.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-5, foreach=False, fused=False)
    before = {name: param.detach().clone() for name, param in model.speech_adapter.named_parameters()}
    trainer(waveform, turns, True).backward()
    optimizer.step()
    assert any(not torch.equal(before[name], param) for name, param in model.speech_adapter.named_parameters())
    monkeypatch.setattr("stage01.train_sft_v2.NEW_TOKENS", 2)
    monkeypatch.setattr("stage01.train_sft_v2._audio", lambda _row, _model: (waveform, turns))
    row = {"id": "synthetic", "natural_end": True}
    checkpoint = tmp_path / "step_1"
    save_joint_sft_checkpoint(model, checkpoint, step=1, manifest_sha256="a" * 64)
    reloaded = build()
    load_joint_sft_checkpoint(reloaded, checkpoint)
    _require_exact(_snapshot(model, row), _snapshot(reloaded, row))

    with (checkpoint / "speech_adapter.safetensors").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_joint_sft_checkpoint(build(), checkpoint)

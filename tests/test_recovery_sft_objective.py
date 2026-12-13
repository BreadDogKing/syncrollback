import hashlib
import wave

import numpy as np
import pytest
import torch

from stage01 import recovery_sft_objective as recovery
from stage01.train_multiturn_sft import MultiTurnLoRA, build_teacher_forced_input
from stage01.train_recovery_sft import RecoveryTrainer, _backward
from test_stage01_pipeline_e2e import _build_tiny_backbone


def _pair(tmp_path):
    wav_path = tmp_path / "test.wav"
    samples = np.arange(3 * recovery.CHUNK, dtype="<i2")
    pcm = samples[17:17 + 2 * recovery.CHUNK].tobytes()
    with wave.open(str(wav_path), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        handle.writeframes(samples.tobytes())
    return {
        "id": "test", "current_turn_index": 1, "natural_end": False,
        "cutoff_samples": 2 * recovery.CHUNK, "start_sample": 17, "wav_path": str(wav_path),
        "prefix_pcm_sha256": hashlib.sha256(pcm).hexdigest(),
        "complete_history": ["甲乙"], "withheld_history": [""],
        "complete_target_zh": "", "withheld_target_zh": "甲乙",
    }, pcm


def test_recovery_pair_uses_same_hashed_audio_and_only_moves_the_withheld_text(tmp_path):
    model = _build_tiny_backbone()
    row, pcm = _pair(tmp_path)
    wav, complete, withheld = recovery.load_recovery_pair(row, model)
    assert wav.tobytes() == (np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768).tobytes()
    target = model.tokenizer.encode("甲乙", add_special_tokens=False)
    assert target
    assert complete == [(recovery.CHUNK, target), (2 * recovery.CHUNK, [])]
    assert withheld == [(recovery.CHUNK, []), (2 * recovery.CHUNK, target)]


@pytest.mark.parametrize("change", [
    {"natural_end": True}, {"cutoff_samples": 15359}, {"withheld_history": ["甲乙"]},
    {"prefix_pcm_sha256": "0" * 64}, {"start_sample": -1}, {"withheld_target_zh": ""},
])
def test_recovery_pair_rejects_drift(tmp_path, change):
    model = _build_tiny_backbone()
    row, _ = _pair(tmp_path)
    with pytest.raises(ValueError):
        recovery.load_recovery_pair({**row, **change}, model)


def test_loss_selects_only_current_nonfinal_labels(tmp_path):
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    row, _ = _pair(tmp_path)
    wav, complete, withheld = recovery.load_recovery_pair(row, model)
    for turns in (complete, withheld):
        selected = len(turns[-1][1]) + 1
        embeds, positions, labels = build_teacher_forced_input(model, wav, turns, natural_end=False)
        diagnostics = []
        handle = model.llm.register_forward_pre_hook(
            lambda _module, _args, kwargs: diagnostics.append(kwargs), with_kwargs=True,
        )
        try:
            loss, count = recovery.current_recovery_loss(model, wav, turns)
        finally:
            handle.remove()
        assert count == selected
        assert len(diagnostics) == 1
        assert torch.equal(diagnostics[0]["inputs_embeds"], embeds)
        assert torch.equal(diagnostics[0]["logits_to_keep"], positions[-selected:])
        logits = model.llm(inputs_embeds=embeds, logits_to_keep=positions, use_cache=False).logits
        reference = torch.nn.functional.cross_entropy(logits[0, -selected:].float(), labels[-selected:])
        torch.testing.assert_close(loss, reference)


@pytest.mark.parametrize("enabled, expected", [(False, 0.0), (True, 0.25)])
def test_matched_objective_changes_only_withheld_gradient(enabled, expected):
    primary, covered, withheld = (torch.tensor(2.0, requires_grad=True) for _ in range(3))
    recovery.combine_recovery_losses(primary, covered, withheld, enabled=enabled).backward()
    assert primary.grad.item() == 1.0
    assert covered.grad.item() == 0.25
    assert withheld.grad.item() == expected


@pytest.mark.parametrize("mode, expected", [("row", 0.25), ("token", 0.5)])
def test_auxiliary_weight_preserves_row_mode_and_supports_token_balancing(mode, expected):
    assert recovery.auxiliary_weight(0.25, 4, mode=mode, mean_token_count=2.0) == expected


def test_auxiliary_weight_disables_zero_base_and_rejects_unknown_mode():
    assert recovery.auxiliary_weight(0.0, 0, mode="token", mean_token_count=0.0) == 0.0
    with pytest.raises(ValueError):
        recovery.auxiliary_weight(0.25, 1, mode="bad", mean_token_count=1.0)


def test_recovery_trainer_backpropagates_through_adapter_and_lora_without_unfreezing_base(tmp_path):
    row, _ = _pair(tmp_path)
    model = _build_tiny_backbone()
    MultiTurnLoRA(model, rank=16, joint_adapter=True)
    model.requires_grad_(False)
    trainer = RecoveryTrainer(model)
    wav, complete, withheld = recovery.load_recovery_pair(row, model)
    _backward(trainer, wav, complete, False, 1.0)
    _backward(trainer, wav, complete, False, 0.25, auxiliary=True)
    snapshots = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    _backward(trainer, wav, withheld, False, 0.0, auxiliary=True)
    assert snapshots and all(torch.equal(param.grad, snapshots[name]) for name, param in model.named_parameters()
                             if name in snapshots)
    _backward(trainer, wav, withheld, False, 0.25, auxiliary=True)
    assert all(any(not torch.equal(param.grad, snapshots[name]) for name, param in group)
               for group in trainer.groups.values())
    assert all(param.grad is None for param in model.parameters() if not param.requires_grad)

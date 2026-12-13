import numpy as np
import pytest
import torch

from stage01.train_multiturn_sft import MultiTurnLoRA, build_teacher_forced_input, parse_turns
from test_stage01_pipeline_e2e import _build_tiny_backbone


def _example():
    wav = np.zeros(16_080, dtype=np.float32)
    record = {
        "id": "mock",
        "target_text": "甲乙",
        "turns": [
            {"turn_index": 0, "end_sample": 16_000, "target_text": "", "is_final_turn": False},
            {"turn_index": 1, "end_sample": 16_080, "target_text": "甲乙", "is_final_turn": True},
        ],
    }
    return wav, record


@pytest.mark.parametrize("chunk_samples", [16_000, 15_360])
def test_teacher_forcing_matches_committed_streaming_prefix_and_masks_wait(chunk_samples):
    model = _build_tiny_backbone()
    wav, record = _example()
    wav = wav[:chunk_samples + 80]
    record["turns"][0]["end_sample"] = chunk_samples
    record["turns"][1]["end_sample"] = len(wav)
    turn_data = parse_turns(
        record, model.tokenizer, model._stop_token_ids, len(wav), chunk_samples=chunk_samples,
    )
    inputs, positions, labels = build_teacher_forced_input(model, wav, turn_data)
    expected = [model._streaming_system_prompt_embeds("zh")]
    expected_positions, expected_labels = [], []
    cursor = 0
    im_end = model.tokenizer.encode("<|im_end|>\n")
    for end_sample, token_ids in turn_data:
        prefix, suffix = model._streaming_user_audio_prompt_embeds("zh")
        _, audio = model.encode_speech_with_raw_states(wav[:end_sample], end_sample - cursor)
        assert audio.shape[1] == (chunk_samples // 320 if cursor == 0 else 1)
        expected.extend([prefix, audio, suffix])
        start = sum(part.shape[1] for part in expected) - 1
        expected_positions.extend(range(start, start + len(token_ids) + 1))
        expected_labels.extend([*token_ids, model._im_end_id])
        expected.append(model._encode_ids_embeds([*token_ids, *im_end]))
        cursor = end_sample
    assert torch.equal(inputs, torch.cat(expected, dim=1))
    assert positions.tolist() == expected_positions
    assert labels.tolist() == expected_labels
    assert labels.tolist().count(model._im_end_id) == 2

    with torch.inference_mode():
        logits = model.llm(inputs_embeds=inputs, logits_to_keep=positions, use_cache=False).logits
        state = model.init_streaming_state("zh")
        gathered = []
        cursor = 0
        for end_sample, token_ids in turn_data:
            prefix, suffix = model._streaming_user_audio_prompt_embeds("zh")
            _, audio = model.encode_speech_with_raw_states(wav[:end_sample], end_sample - cursor)
            prompt_and_target = torch.cat(
                [prefix, audio, suffix, model._encode_ids_embeds(token_ids)], dim=1,
            )
            step_out = model.llm(
                inputs_embeds=prompt_and_target, past_key_values=state.past_key_values,
                logits_to_keep=len(token_ids) + 1, use_cache=True,
            )
            gathered.append(step_out.logits)
            state.past_key_values = step_out.past_key_values
            model._append_embeds_to_state(state, model._encode_ids_embeds(im_end))
            cursor = end_sample
        torch.testing.assert_close(logits, torch.cat(gathered, dim=1), atol=1e-5, rtol=1e-4)


def test_target_preflight_rejects_truncation_or_drift():
    model = _build_tiny_backbone()
    wav, record = _example()
    with pytest.raises(ValueError, match="decode cap"):
        parse_turns(record, model.tokenizer, model._stop_token_ids, len(wav), max_new_tokens=2)
    record["turns"][-1]["end_sample"] -= 1
    with pytest.raises(ValueError, match="end_sample"):
        parse_turns(record, model.tokenizer, model._stop_token_ids, len(wav))


def test_target_preflight_rejects_wrong_or_invalid_grid():
    model = _build_tiny_backbone()
    wav, record = _example()
    with pytest.raises(ValueError, match="end_sample"):
        parse_turns(record, model.tokenizer, model._stop_token_ids, len(wav), chunk_samples=15_360)
    with pytest.raises(ValueError, match="chunk_samples"):
        parse_turns(record, model.tokenizer, model._stop_token_ids, len(wav), chunk_samples=0)


def test_lora_updates_only_adapter_and_round_trips(tmp_path):
    from peft import PeftModel

    model = _build_tiny_backbone()
    wav, record = _example()
    targets = parse_turns(record, model.tokenizer, model._stop_token_ids, len(wav))
    trainer = MultiTurnLoRA(model, rank=2)
    trainable = {name: p for name, p in trainer.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in name for name in trainable)
    before = {name: p.detach().clone() for name, p in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-3)
    loss = trainer(wav, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in trainable.values())
    assert all(p.grad is None for p in trainer.parameters() if not p.requires_grad)
    optimizer.step()
    assert any(not torch.equal(p, before[name]) for name, p in trainable.items())
    model.llm.save_pretrained(tmp_path, save_embedding_layers=False)
    fresh = _build_tiny_backbone()
    fresh.llm = PeftModel.from_pretrained(fresh.llm, str(tmp_path)).merge_and_unload().eval()
    inputs, positions, _ = build_teacher_forced_input(model, wav, targets)
    with torch.no_grad():
        opts = {"inputs_embeds": inputs, "logits_to_keep": positions, "use_cache": False}
        torch.testing.assert_close(model.llm(**opts).logits, fresh.llm(**opts).logits, atol=1e-5, rtol=1e-4)

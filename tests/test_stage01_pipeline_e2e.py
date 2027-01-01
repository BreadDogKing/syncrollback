"""End-to-End Integration Smoke Test for Stage 0 + Stage 1 SyncRollback Pipeline.

Exercises the ENTIRE runnable server pipeline on CPU using a tiny real HuggingFace
`Qwen3ForCausalLM` (`2 layers, 4 Q heads / 2 KV heads, SDPA`) + lightweight mock
Whisper encoder + real `WordCompletenessProbe` + real `qwen3_raw_kv_fastdoa` hook +
real `FastDOAObserver` + real `run_stage1_streaming` (all four policies) + real
`evaluate_stage1` (including XCOMET character-level boundary error-span attribution
and Markdown table generation).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from proposed_modules.backbone_simulsense import SpeechAdapter, WhisperQwenSTModel
from proposed_modules.fast_doa_observer import FastDOAObserver
from proposed_modules.qwen3_raw_kv_fastdoa import apply_qwen3_raw_kv_fastdoa_patch
from stage01.calibrate_heads import calibrate_heads_on_backbone
from stage01.evaluate_stage1 import evaluate_policy_dir, format_comparison_markdown
from stage01.run_stage1_streaming import (
    compute_actual_mean_resubmitted_frames,
    load_probe_checkpoint,
    run_stage1_dataset,
    stream_single_utterance,
)
from stage01.train_probe import train_probe_from_features


class _TinyTokenizer:
    """Minimal byte/word tokenizer compatible with WhisperQwenSTModel."""

    eos_token_id = 2
    special_token_ids = {
        "<|im_start|>": 100,
        "<|im_end|>": 2,
        "<|audio_start|>": 101,
        "<|audio_end|>": 102,
        "<|audio_here|>": 1,
        "<think>": 103,
        "</think>": 104,
    }
    last_template_messages = None

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.special_token_ids.get(tok, 1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids = []
        while text:
            matched = next((token for token in self.special_token_ids if text.startswith(token)), None)
            if matched is None:
                ids.append(3 + (ord(text[0]) % 90))
                text = text[1:]
            else:
                ids.append(self.special_token_ids[matched])
                text = text[len(matched):]
        return ids

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    ):
        self.last_template_messages = messages
        rendered = ""
        for message in messages:
            rendered += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n"
            if not enable_thinking:
                rendered += "<think>\n\n</think>\n\n"
        return self.encode(rendered) if tokenize else rendered

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        chars = []
        for tid in token_ids:
            if skip_special_tokens and tid in (0, 1, 2):
                continue
            chars.append(chr(ord("a") + (int(tid) % 26)))
        return "".join(chars)


class _TinyFeatureExtractor:
    def __call__(self, wav, sampling_rate=16000, return_tensors="pt", do_normalize=False):
        n_frames = max(1, int(round(len(wav) / 320.0)))
        feats = torch.zeros((1, 80, n_frames * 2), dtype=torch.float32)
        return SimpleNamespace(input_features=feats)


class _TinyWhisperEncoder(nn.Module):
    def __init__(self, d_model: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(d_model=d_model)
        self.proj = nn.Linear(80, d_model)

    def forward(self, input_features: torch.Tensor):
        # Downsample time by 2x to emulate Whisper 50 Hz output
        x = input_features[:, :, ::2].transpose(1, 2)  # [B, T, 80]
        return SimpleNamespace(last_hidden_state=self.proj(x))


def _build_tiny_backbone(streaming_prompt_mode: str = "standard") -> WhisperQwenSTModel:
    torch.manual_seed(0)
    qwen_cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    qwen_cfg._attn_implementation = "sdpa"
    llm = Qwen3ForCausalLM(qwen_cfg).eval()
    apply_qwen3_raw_kv_fastdoa_patch(llm)

    encoder = _TinyWhisperEncoder(d_model=32).eval()
    adapter = SpeechAdapter(speech_dim=32, llm_dim=64).eval()
    return WhisperQwenSTModel(
        speech_encoder=encoder,
        feature_extractor=_TinyFeatureExtractor(),
        speech_adapter=adapter,
        llm=llm,
        tokenizer=_TinyTokenizer(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        streaming_prompt_mode=streaming_prompt_mode,
    )


class _FakeStreamingModel:
    sample_rate = 16000
    samples_per_frame = 320

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.tokenizer = SimpleNamespace(decode=lambda *_args, **_kwargs: "译文")
        self.committed_audio_frames: list[int] = []

    def init_streaming_state(self, _tgt_lang: str):
        return {}

    def encode_speech_with_raw_states(self, context_wav, cur_samples: int):
        frame_count = int(round(cur_samples / self.samples_per_frame))
        return torch.zeros((1, frame_count, 32)), torch.zeros((1, frame_count, 64))

    def draft_turn(self, state, adapted_speech_embeds, **_kwargs):
        return SimpleNamespace(
            draft_token_ids=[7],
            draft_token_probs=[0.5],
            draft_text="译文",
            stop_reason=SimpleNamespace(value="max_tokens"),
            draft_to_audio_attn=None,
            num_audio_frames_in_turn=int(adapted_speech_embeds.shape[1]),
        )

    def commit_turn(self, **kwargs):
        self.committed_audio_frames.append(int(kwargs["keep_audio_frames"]))


class _TailTruncationProbe:
    def predict_probs(self, raw_whisper_states):
        frame_count = int(raw_whisper_states.shape[1])
        onset = torch.zeros((1, frame_count))
        onset[0, frame_count - 8] = 1.0
        unfinished = torch.zeros_like(onset)
        unfinished[0, -1] = 1.0
        active = torch.ones_like(onset)
        return onset, unfinished, active


class _TailTruncationModel(_FakeStreamingModel):
    def draft_turn(self, state, adapted_speech_embeds, *, observer=None, **_kwargs):
        frame_count = int(adapted_speech_embeds.shape[1])
        attention = None
        if observer is not None:
            attention = torch.zeros((2, frame_count))
            attention[0, 4] = 1.0
            attention[1, -4:] = 1.0
        return SimpleNamespace(
            draft_token_ids=[7, 8],
            draft_token_probs=[0.95, 0.5],
            draft_text="译文",
            stop_reason=SimpleNamespace(value="max_tokens"),
            draft_to_audio_attn=attention,
            num_audio_frames_in_turn=frame_count,
        )


def test_all_policies_apply_the_same_external_tail_truncation_rule():
    wav = np.zeros(16000 * 1 + 3200, dtype=np.float32)
    for policy in ("no_retain", "repeated_input", "fixed_holdback", "selective_retain"):
        _, audits = stream_single_utterance(
            _TailTruncationModel(),
            wav,
            utt_id=policy,
            tgt_lang="zh",
            policy=policy,
            chunk_ms=1000,
            probe=_TailTruncationProbe(),
            observer=object(),
            fixed_mean_frames=8,
            max_retain_frames=12,
            enable_external_tail_truncation=True,
        )
        first_turn = audits[0]
        assert first_turn["raw_draft_tokens"] == 2
        assert first_turn["accepted_tokens"] == 1
        assert first_turn["external_rule_truncated"] is True


@pytest.mark.parametrize("policy", ["no_retain", "fixed_holdback", "semantic_only", "sync_holdback_no_trunc"])
def test_default_policies_disable_external_text_truncation(policy):
    wav = np.zeros(15360 + 8 * 320, dtype=np.float32)
    model = _FakeStreamingModel() if policy == "no_retain" else _SemanticStreamingModel()
    _, audits = stream_single_utterance(
        model, wav, utt_id=f"default-{policy}", tgt_lang="zh",
        policy=policy, chunk_ms=960,
        probe=_TailTruncationProbe(), observer=object())
    assert all(not turn["external_rule_truncated"] for turn in audits)
    assert all(turn["accepted_ids"] == turn["raw_draft_ids"] for turn in audits)


def test_full_policy_cannot_silently_cut_when_disabled():
    with pytest.raises(ValueError, match="requires draft truncation"):
        stream_single_utterance(
            _SemanticStreamingModel(), np.zeros(15360 + 320, dtype=np.float32),
            utt_id="rollback-default", tgt_lang="zh", policy="sync_rollback_full",
            chunk_ms=960, probe=_TailTruncationProbe(), observer=object())


def test_budget_match_counts_old_frames_received_on_final_input(tmp_path: Path):
    audit_path = tmp_path / "turn_audit.jsonl"
    audit_path.write_text(
        '\n'.join(
            json.dumps(row)
            for row in (
                {"is_final_turn": False, "actual_resubmitted_old_frames": 0},
                {"is_final_turn": True, "actual_resubmitted_old_frames": 7},
            )
        )
        + "\n",
        encoding="utf-8",
    )

    assert compute_actual_mean_resubmitted_frames(audit_path) == 7.0


@pytest.mark.parametrize('policy,expected', [('probe_only', 9), ('mfa_word_holdback', 15)])
def test_independent_commit_and_final_receive(policy, expected, monkeypatch):
    import stage01.run_stage1_streaming as streaming

    def forbidden(**kwargs):
        pytest.fail('Independent policy went through attention coordination')

    monkeypatch.setattr(streaming, 'coordinate_text_commit_and_tail_retention', forbidden)
    model = _FakeStreamingModel()
    _, turns = stream_single_utterance(
        model, np.zeros(15360 + 320, dtype=np.float32), utt_id='cut', tgt_lang='zh',
        policy=policy, chunk_ms=960, enable_external_tail_truncation=False,
        probe=_TailTruncationProbe() if policy == 'probe_only' else None, word_intervals=[[10560, 15520]])
    assert [turn['planned_retain_frames'] for turn in turns] == [expected, 0]
    assert [turn['actual_resubmitted_old_frames'] for turn in turns] == [0, expected]
    assert model.committed_audio_frames == [48 - expected, expected + 1]
    assert all(turn['accepted_ids'] == turn['raw_draft_ids'] for turn in turns)


@pytest.mark.parametrize("policy,kwargs,expected_retain", [
    ("pre_decode_c2", {"probe": _TailTruncationProbe()}, 9),
    ("pre_decode_fixed", {"fixed_quotas": [8]}, 8),
    ("pre_decode_mfa", {"word_intervals": [[10560, 15520]]}, 15),
])
def test_pre_decode_policies_draft_and_commit_the_same_prefix(policy, kwargs, expected_retain):
    model = _FakeStreamingModel()
    _, turns = stream_single_utterance(
        model, np.zeros(15360 + 320, dtype=np.float32), utt_id=policy, tgt_lang="zh",
        policy=policy, chunk_ms=960, enable_external_tail_truncation=False, **kwargs)
    assert [t["planned_retain_frames"] for t in turns] == [expected_retain, 0]
    assert [t["encoder_valid_frames"] for t in turns] == [48, expected_retain + 1]
    assert [t["llm_draft_frames"] for t in turns] == [48 - expected_retain, expected_retain + 1]
    assert model.committed_audio_frames == [48 - expected_retain, expected_retain + 1]
    assert [t["committed_audio_frames"] for t in turns] == [t["llm_draft_frames"] for t in turns]
    assert [t["llm_repeated_frames"] for t in turns] == [0, 0]


def test_pre_decode_zero_retain_matches_no_retain_draft_lengths():
    class NoBoundaryProbe:
        def predict_probs(self, raw):
            z = torch.zeros((1, raw.shape[1]))
            return z, z, z

    wav = np.zeros(15360 + 320, dtype=np.float32)
    baseline = _FakeStreamingModel()
    candidate = _FakeStreamingModel()
    _, base_turns = stream_single_utterance(
        baseline, wav, utt_id="zero", tgt_lang="zh", policy="no_retain", chunk_ms=960,
        enable_external_tail_truncation=False, probe=NoBoundaryProbe())
    _, pre_turns = stream_single_utterance(
        candidate, wav, utt_id="prezero", tgt_lang="zh", policy="pre_decode_c2", chunk_ms=960,
        enable_external_tail_truncation=False, probe=NoBoundaryProbe())
    assert [t["planned_retain_frames"] for t in pre_turns] == [0, 0]
    assert [t["llm_draft_frames"] for t in pre_turns] == [t["num_audio_frames_in_turn"] for t in base_turns]
    assert [t["committed_audio_frames"] for t in pre_turns] == [t["committed_audio_frames"] for t in base_turns]


def test_repeated_input_matches_fixed_budget_and_commits_all_audio():
    wav = np.zeros(16000 * 2 + 6400, dtype=np.float32)
    fixed_model = _FakeStreamingModel()
    repeated_model = _FakeStreamingModel()

    _, fixed_audits = stream_single_utterance(
        fixed_model,
        wav,
        utt_id="fixed",
        tgt_lang="zh",
        policy="fixed_holdback",
        chunk_ms=1000,
        fixed_mean_frames=3.25,
        enable_external_tail_truncation=False,
    )
    _, repeated_audits = stream_single_utterance(
        repeated_model,
        wav,
        utt_id="repeated",
        tgt_lang="zh",
        policy="repeated_input",
        chunk_ms=1000,
        fixed_mean_frames=3.25,
        enable_external_tail_truncation=False,
    )

    assert [row["planned_retain_frames"] for row in repeated_audits] == [
        row["planned_retain_frames"] for row in fixed_audits
    ]
    assert [row["actual_resubmitted_old_frames"] for row in repeated_audits] == [
        row["actual_resubmitted_old_frames"] for row in fixed_audits
    ]
    assert repeated_model.committed_audio_frames == [
        row["num_audio_frames_in_turn"] for row in repeated_audits
    ]
    assert fixed_model.committed_audio_frames == [
        row["num_audio_frames_in_turn"] - row["planned_retain_frames"]
        for row in fixed_audits
    ]


def test_stage0_and_stage1_full_e2e_pipeline(tmp_path: Path) -> None:
    model = _build_tiny_backbone()

    # 1. Write 2 synthetic 2.4-second WAV files + word-aligned manifest
    wav_paths = []
    manifest_records = []
    for idx in range(2):
        wav_p = tmp_path / f"utt_{idx}.wav"
        t = np.linspace(0.0, 2.4, int(16000 * 2.4), dtype=np.float32)
        audio = 0.1 * np.sin(2.0 * np.pi * (220.0 + 40.0 * idx) * t)
        sf.write(str(wav_p), audio, 16000)
        wav_paths.append(wav_p)
        manifest_records.append(
            {
                "id": f"utt_{idx}",
                "wav_path": str(wav_p),
                "natural_end": idx == 0,
                "source_text": "neural machine translation works well",
                "target_text": "abcdef",
                "words": [
                    {"word": "neural", "start": 0.10, "end": 0.50},
                    {"word": "machine", "start": 0.50, "end": 1.20},  # straddles 1.0s cut!
                    {"word": "translation", "start": 1.25, "end": 1.90},
                ],
            }
        )

    # 2. Stage 0a: Train 3-channel WordCompletenessProbe & save/reload checkpoint
    synth_items = [
        (torch.randn(120, 32), [(0.10, 0.50), (0.50, 1.20), (1.25, 1.90)])
        for _ in range(6)
    ]
    probe, probe_metrics = train_probe_from_features(
        synth_items,
        encoder_dim=32,
        device=torch.device("cpu"),
        epochs=2,
        batch_size=3,
    )
    assert "onset_f1" in probe_metrics and "cut40ms_detection_acc" in probe_metrics
    probe_ckpt = tmp_path / "probe.pt"
    torch.save(
        {
            "state_dict": probe.state_dict(),
            "config": {"encoder_dim": 32, "hidden_dim": 256, "kernel_size": 3},
            "metrics": probe_metrics,
        },
        probe_ckpt,
    )
    reloaded_probe = load_probe_checkpoint(probe_ckpt, torch.device("cpu"))

    # 3. Stage 0b: Calibrate Top-4 GQA alignment heads natively under SDPA
    calib_res = calibrate_heads_on_backbone(
        model,
        manifest_records,
        tgt_lang="zh",
        top_k=4,
        max_samples=2,
    )
    assert calib_res["num_calibration_utterances"] == 2
    assert len(calib_res["selected_heads"]) == 4
    observer = FastDOAObserver([(int(l), int(h)) for l, h in calib_res["selected_heads"]])

    # 4. Stage 1: Run all four controls with matched replay budgets.
    out_no = tmp_path / "no_retain"
    out_sel = tmp_path / "selective_retain"
    out_fix = tmp_path / "fixed_holdback"

    sum_no = run_stage1_dataset(
        model=model,
        records=manifest_records,
        output_dir=out_no,
        tgt_lang="zh",
        policy="no_retain",
        chunk_ms=1000,
        max_new_tokens=4,
        probe=reloaded_probe,
        observer=observer,
        max_kv_len=120,  # also exercises asymmetric Raw-KV pruning!
    )
    sum_sel = run_stage1_dataset(
        model=model,
        records=manifest_records,
        output_dir=out_sel,
        tgt_lang="zh",
        policy="selective_retain",
        chunk_ms=1000,
        max_new_tokens=4,
        probe=reloaded_probe,
        observer=observer,
        max_kv_len=120,
    )
    matched_budget = compute_actual_mean_resubmitted_frames(out_sel / "turn_audit.jsonl")
    sum_fix = run_stage1_dataset(
        model=model,
        records=manifest_records,
        output_dir=out_fix,
        tgt_lang="zh",
        policy="fixed_holdback",
        chunk_ms=1000,
        max_new_tokens=4,
        probe=reloaded_probe,
        observer=observer,
        fixed_mean_frames=matched_budget,
        max_kv_len=120,
    )
    out_repeat = tmp_path / "repeated_input"
    sum_repeat = run_stage1_dataset(
        model=model,
        records=manifest_records,
        output_dir=out_repeat,
        tgt_lang="zh",
        policy="repeated_input",
        chunk_ms=1000,
        max_new_tokens=4,
        probe=reloaded_probe,
        observer=observer,
        fixed_mean_frames=matched_budget,
        max_kv_len=120,
    )

    assert sum_no["actual_mean_resubmitted_old_frames"] == 0.0
    assert sum_sel["num_utterances"] == 2
    assert sum_fix["num_utterances"] == 2
    assert sum_repeat["actual_mean_resubmitted_old_frames"] == sum_fix["actual_mean_resubmitted_old_frames"]
    repeated_audits = [json.loads(line) for line in (out_repeat / "turn_audit.jsonl").read_text().splitlines()]
    fixed_audits = [json.loads(line) for line in (out_fix / "turn_audit.jsonl").read_text().splitlines()]
    assert [row["planned_retain_frames"] for row in repeated_audits] == [
        row["planned_retain_frames"] for row in fixed_audits
    ]
    assert all(row["committed_audio_frames"] == row["num_audio_frames_in_turn"] for row in repeated_audits)

    # 5. Stage 1 Evaluator + XCOMET character-level boundary error-span attribution + Markdown table
    mock_xcomet = {
        "utt_0": {"score": 0.85, "error_spans": [{"start": 0, "end": 2, "severity": "major"}]},
        "utt_1": {"score": 0.90, "error_spans": []},
    }
    eval_results = [
        evaluate_policy_dir(
            d,
            manifest_records,
            tgt_lang="zh",
            precomputed_xcomet=mock_xcomet,
        )
        for d in (out_no, out_repeat, out_fix, out_sel)
    ]
    md_table = format_comparison_markdown(eval_results)
    assert "| Policy |" in md_table
    assert "selective_retain" in md_table
    assert "fixed_holdback" in md_table
    assert "repeated_input" in md_table
    assert "no_retain" in md_table
    for res in eval_results:
        assert res["split_word_diagnostics"]["total_split_words"] == 2
        assert abs(res["xcomet"]["xcomet_mean"] - 87.5) < 1e-6


def test_official_streaming_user_prompt_includes_audio_markers():
    model = _build_tiny_backbone()
    with torch.no_grad():
        embedding = model.embed_tokens.weight
        embedding.copy_(torch.arange(embedding.numel(), dtype=embedding.dtype).reshape_as(embedding))

    prefix, suffix = model._streaming_user_audio_prompt_embeds("zh")

    expected_start = model.embed_tokens(
        torch.tensor([[_TinyTokenizer.special_token_ids["<|audio_start|>"]]])
    )[0, 0, 0].item()
    expected_end = model.embed_tokens(
        torch.tensor([[_TinyTokenizer.special_token_ids["<|audio_end|>"]]])
    )[0, 0, 0].item()
    assert prefix[0, -1, 0].item() == expected_start
    assert suffix[0, 0, 0].item() == expected_end
    message = model.tokenizer.last_template_messages[-1]
    assert message["role"] == "user"
    assert "Chinese translation for the following English speech" in message["content"]
    assert "<|audio_start|><|audio_here|><|audio_end|>" in message["content"]

    model._streaming_system_prompt_embeds("zh")
    system_message = model.tokenizer.last_template_messages[0]
    assert system_message == {
        "role": "system",
        "content": (
            "You are a professional speech translation assistant. Your task is to:\n"
            "1. Listen carefully to the audio input\n"
            "2. Translate the content into target language natually and fluently\n"
            "3. Preserve the speaker's tone, intent, and cultural nuances\n"
            "4. Handle disfluencies (um, uh, pauses) appropriately - either smooth them out or preserve them based on context\n\n"
            "Provide only the translated text without explanations unless specifically asked."
        ),
    }


def test_new_speech_only_prompt_preserves_audio_wrapper_and_requests_incremental_translation():
    model = _build_tiny_backbone(streaming_prompt_mode="new_speech_only")

    prefix, suffix = model._streaming_user_audio_prompt_embeds("zh")

    message = model.tokenizer.last_template_messages[-1]
    assert message["role"] == "user"
    assert message["content"] == (
        "Please translate only the newly supplied English speech segment into Chinese; "
        "do not repeat earlier speech.\n"
        "<|audio_start|><|audio_here|><|audio_end|>"
    )
    assert prefix.shape[1] > 0
    assert suffix.shape[1] > 0


def _write_minimal_eval_artifacts(exp_dir: Path, prediction_ids: list[str]) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "instances.omnisteval.jsonl").write_text(
        "".join(
            json.dumps({"index": uid, "prediction": "译文", "delays": [1.0], "elapsed": [2.0]}) + "\n"
            for uid in prediction_ids
        ),
        encoding="utf-8",
    )
    (exp_dir / "turn_audit.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "utt_id": uid,
                    "char_start": 0,
                    "char_end": 2,
                    "cut_in_unfinished_word": False,
                    "long_pause_unconsumed_flag": False,
                }
            )
            + "\n"
            for uid in prediction_ids
        ),
        encoding="utf-8",
    )
    (exp_dir / "run_summary.json").write_text('{"policy":"no_retain"}', encoding="utf-8")


def test_evaluator_rejects_incomplete_prediction_coverage(tmp_path: Path):
    exp_dir = tmp_path / "incomplete_predictions"
    _write_minimal_eval_artifacts(exp_dir, ["utt_0"])
    manifest = [
        {"id": "utt_0", "target_text": "参考", "source_text": "source"},
        {"id": "utt_1", "target_text": "参考", "source_text": "source"},
    ]

    with pytest.raises(RuntimeError, match="Prediction coverage"):
        evaluate_policy_dir(exp_dir, manifest, tgt_lang="zh")


def test_evaluator_requires_full_xcomet_coverage(tmp_path: Path):
    exp_dir = tmp_path / "complete_predictions"
    _write_minimal_eval_artifacts(exp_dir, ["utt_0", "utt_1"])
    manifest = [
        {"id": "utt_0", "target_text": "参考", "source_text": "source"},
        {"id": "utt_1", "target_text": "参考", "source_text": "source"},
    ]

    with pytest.raises(RuntimeError, match="XCOMET coverage"):
        evaluate_policy_dir(
            exp_dir,
            manifest,
            tgt_lang="zh",
            precomputed_xcomet={"utt_0": {"score": 0.8, "error_spans": []}},
            require_xcomet=True,
        )


def test_evaluator_uses_only_aligned_rows_for_boundary_rates(tmp_path: Path):
    exp_dir = tmp_path / "mixed_alignment"
    _write_minimal_eval_artifacts(exp_dir, ["utt_0", "utt_1"])
    (exp_dir / "turn_audit.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "utt_id": uid,
                    "char_start": 0,
                    "char_end": 2,
                    "cut_in_unfinished_word": True,
                    "chunk_end_ms": 1000,
                    "long_pause_unconsumed_flag": False,
                }
            )
            + "\n"
            for uid in ("utt_0", "utt_1")
        ),
        encoding="utf-8",
    )
    manifest = [
        {"id": "utt_0", "target_text": "参考", "source_text": "source",
         "words": [{"word": "word", "start": 0.5, "end": 1.2}]},
        {"id": "utt_1", "target_text": "参考", "source_text": "source", "words": []},
    ]

    result = evaluate_policy_dir(
        exp_dir,
        manifest,
        tgt_lang="zh",
        precomputed_xcomet={
            "utt_0": {"score": 0.8, "error_spans": []},
            "utt_1": {
                "score": 0.7,
                "error_spans": [{"start": 0, "end": 2, "severity": "major"}],
            },
        },
        require_xcomet=True,
    )

    assert result["xcomet"]["num_scored"] == 2
    assert result["xcomet"]["boundary_metric_utterances"] == 1
    assert result["xcomet"]["boundary_metric_unaligned_excluded"] == 1
    assert result["xcomet"]["boundary_turn_error_rate"] == 0.0
    assert result["split_word_diagnostics"]["aligned_utterances"] == 1
    assert result["split_word_diagnostics"]["unaligned_utterances"] == 1


def test_evaluator_rejects_xcomet_score_count_mismatch(tmp_path: Path, monkeypatch):
    exp_dir = tmp_path / "short_xcomet"
    _write_minimal_eval_artifacts(exp_dir, ["utt_0", "utt_1"])
    fake_comet = ModuleType("comet")
    fake_comet.download_model = lambda _name: "mock-checkpoint"
    fake_comet.load_from_checkpoint = lambda _path: SimpleNamespace(
        predict=lambda *_args, **_kwargs: SimpleNamespace(
            scores=[0.8],
            metadata=SimpleNamespace(error_spans=[[]]),
        )
    )
    monkeypatch.setitem(sys.modules, "comet", fake_comet)
    manifest = [
        {"id": uid, "target_text": "参考", "source_text": "source"}
        for uid in ("utt_0", "utt_1")
    ]

    with pytest.raises(RuntimeError, match="XCOMET evaluation failed.*score/span count mismatch"):
        evaluate_policy_dir(
            exp_dir,
            manifest,
            tgt_lang="zh",
            comet_model="mock/XCOMET",
            require_xcomet=True,
        )


def test_readonly_alignment_rows_with_real_qwen3_cache():
    from stage01.alignatt_diagnostic import AlignmentRows

    model = _build_tiny_backbone()
    state = model.init_streaming_state("zh")
    columns = []
    for turn in range(2):
        _, emb = model.encode_speech_with_raw_states(
            context_wav=np.zeros((turn + 1) * 3200, dtype=np.float32), cur_samples=3200,
        )
        before = state.past_key_values.get_seq_length()
        plain = model.draft_turn(state, emb, max_new_tokens=3, is_final_turn=bool(turn))
        observer = AlignmentRows(model.llm.config)
        observer.check = True
        trial = model.draft_turn(state, emb, observer=observer, max_new_tokens=3, is_final_turn=bool(turn))
        assert trial.draft_token_ids == plain.draft_token_ids and trial.stop_reason == plain.stop_reason
        assert state.past_key_values.get_seq_length() == before
        columns.extend(range(*observer.audio))
        probs, info = observer.finish(len(trial.draft_token_ids), columns)
        assert probs.shape == (8, len(trial.draft_token_ids) + 1, len(columns))
        assert info["ref_error"] < 1e-6 and info["sum_error"] < 1e-6
        model.commit_turn(state, emb, trial.draft_token_ids, keep_audio_frames=emb.shape[1],
                          is_final_turn=bool(turn))
        assert state.turn_spans[-1].audio_span == observer.audio
        assert state.turn_spans[-1].text_span[0] == info["positions"][0] + 1


class _SemanticStreamingModel(_FakeStreamingModel):
    def __init__(self):
        super().__init__()
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "译文"[:len(ids)])

    def draft_turn(self, state, adapted_speech_embeds, *, source_frame_start=None, **kwargs):
        n = int(adapted_speech_embeds.shape[1])
        rows = torch.zeros((2,n),dtype=torch.float32)
        if n:
            rows[0,min(4,n-1)] = 1.0
            rows[1,max(0,n-4):] = 1.0/min(4, n)
        maps = [dict(column_start=0,column_end=n,
                     source_start_frame=source_frame_start,
                     source_end_frame=None if source_frame_start is None else source_frame_start+n,
                     turn_index=0,version=0)] if n else []
        return SimpleNamespace(
            draft_token_ids=[7,8],draft_token_probs=[.95,.95],
            draft_text="译文",stop_reason=SimpleNamespace(value="max_tokens"),
            draft_to_audio_attn=rows,num_audio_frames_in_turn=n,
            first_step_stop_prob=.125,sampling_temperature=0.0,
            draft_to_audio_readback=rows,per_head_readback=torch.stack([rows,rows]),
            audio_column_map=maps,observer_abstain=False,
        )


@pytest.mark.parametrize("policy,truncate", [
    ("semantic_only",False),("sync_holdback_no_trunc",False),("sync_rollback_full",True),
])
def test_semantic_policies_keep_s_d_k_and_audit_prefix(policy,truncate):
    from stage01.run_stage1_streaming import stream_single_utterance

    _, turns = stream_single_utterance(
        _SemanticStreamingModel(),np.zeros(15360+320,dtype=np.float32),
        utt_id=policy,tgt_lang="zh",policy=policy,chunk_ms=960,
        probe=_TailTruncationProbe(),observer=object(),
        enable_external_tail_truncation=truncate,
    )
    first=turns[0]
    import json
    json.dumps(turns, allow_nan=False)
    assert first["encoder_valid_frames"] == 48
    assert first["llm_draft_frames"] == first["encoder_valid_frames"]
    assert first["committed_audio_frames"] == first["encoder_valid_frames"]-first["planned_retain_frames"]
    assert first["keep_audio_frames"] == first["committed_audio_frames"]
    assert first["first_step_stop_prob"] == .125 and first["sampling_temperature"] == 0
    state=first["coverage_state"]
    assert state["semantic_status"] == "UNKNOWN"
    assert state["coverage_update"]["committed_token_count"] == len(first["accepted_prefix"])
    assert first["truncated_suffix"] == first["raw_draft_ids"][len(first["accepted_prefix"]):]
    if policy == "semantic_only":
        assert state["a_frames"] == 0
    if policy == "sync_rollback_full":
        assert first["external_rule_truncated"]
    if policy == "sync_holdback_no_trunc":
        assert not first["external_rule_truncated"]
    assert turns[-1]["is_final_turn"] and turns[-1]["planned_retain_frames"] == 0


def test_semantic_full_policy_falls_back_when_readback_abstains():
    from stage01.run_stage1_streaming import stream_single_utterance

    class AbstainingModel(_SemanticStreamingModel):
        def draft_turn(self,*args,**kwargs):
            row=super().draft_turn(*args,**kwargs)
            row.draft_to_audio_attn=None
            row.draft_to_audio_readback=None
            row.per_head_readback=None
            row.audio_column_map=[]
            row.observer_abstain=True
            return row

    _, turns = stream_single_utterance(
        AbstainingModel(),np.zeros(15360+320,dtype=np.float32),
        utt_id="abstain",tgt_lang="zh",policy="sync_rollback_full",chunk_ms=960,
        probe=_TailTruncationProbe(),observer=object(),enable_external_tail_truncation=True,
    )
    first=turns[0]
    import json
    json.dumps(turns, allow_nan=False)
    assert first["coverage_state"]["coverage_update"]["observer_abstain"]
    assert first["accepted_prefix"] == first["raw_draft"]
    assert not first["truncated_suffix"]


def test_draft_turn_exposes_prefill_stop_prob_without_an_extra_forward():
    from proposed_modules.fast_doa_observer import FastDOAObserver

    model=_build_tiny_backbone()
    state=model.init_streaming_state("zh")
    calls=[]
    original=model.llm.forward
    def counted(*args,**kwargs):
        output=original(*args,**kwargs)
        calls.append(output)
        return output
    model.llm.forward=counted
    observer=FastDOAObserver([(0,0)])
    result=model.draft_turn(state,torch.zeros((1,4,64)),observer=observer,
                            max_new_tokens=2,source_frame_start=100)
    expected=torch.softmax(calls[0].logits[:,-1,:].float(),dim=-1)[
        0,list(model._stop_token_ids)].sum()
    assert result.first_step_stop_prob == pytest.approx(float(expected))
    assert len(calls) == len(result.draft_token_ids)+1
    assert result.sampling_temperature == 0
    assert result.draft_to_audio_readback.shape[0] == len(result.draft_token_ids)
    assert result.audio_column_map[0]["source_start_frame"] == 100
    assert result.audio_column_map[0]["source_end_frame"] == 104


def test_no_observer_preserves_first_stop_probability():
    from proposed_modules.fast_doa_observer import FastDOAObserver
    model = _build_tiny_backbone()
    state = model.init_streaming_state("zh")
    speech = torch.zeros((1, 4, 64))
    observed = model.draft_turn(state, speech, observer=FastDOAObserver([(0, 0)]),
                                max_new_tokens=2, source_frame_start=0)
    plain = model.draft_turn(state, speech, max_new_tokens=2)
    assert plain.first_step_stop_prob > 0
    assert plain.first_step_stop_prob == pytest.approx(observed.first_step_stop_prob)


def test_fold_and_measured_quota_cli_receipts(tmp_path, monkeypatch):
    """The CLI loads a synthetic signed manifest. Only model weights are substituted."""
    from hashlib import sha256
    from stage01 import run_stage1_streaming as runner
    from stage01.ddev_review import fixed_schedules, fit_commit_folds

    def save(name, data):
        path = tmp_path/name
        path.write_text(json.dumps(data))
        return str(path), sha256(path.read_bytes()).hexdigest()

    folds = {str(i): i % 5 for i in range(40)}
    cal = fit_commit_folds(folds, {t: [] for t in folds})
    wav = tmp_path/"speech.wav"
    sf.write(wav, np.zeros(2*15360), 16000)
    manifest, digest = save("sample.jsonl", dict(id="s", talk="0", wav_path=str(wav), samples=30720, natural_end=True))
    probe, probe_hash = save("test.pt", {})
    _, checkpoint_hash = save("checkpoint.json", {})
    settings = dict(
        folds=folds, fold_calibration=cal, head_group="Legacy-K6", empty_turn_policy="E0",
        chunk_frames=48, max_tail_frames=35, inputs=dict(candidate=digest,
        short_window_step500=checkpoint_hash, c2_weights=probe_hash))
    path, pin = save("example.json", settings)
    common = ["run", "--manifest-jsonl", manifest, "--whisper-path", "tiny", "--qwen-path", "tiny",
              "--simulsense-dir", "tiny", "--tgt-lang", "zh", "--device", "cpu", "--chunk-ms", "960",
              "--explicit-end-of-speech", "--whisper-do-normalize", "--whisper-left-context-ms", "15000",
              "--joint-sft-checkpoint", str(tmp_path), "--frozen-protocol-json", path,
              "--protocol-sha256", pin]
    monkeypatch.setattr(runner.WhisperQwenSTModel, "from_simulsense_dir",
                        lambda **kwargs: _SemanticStreamingModel())
    monkeypatch.setattr(runner, "load_probe_checkpoint", lambda *args: _TailTruncationProbe())
    # Never relabel a frozen K8 receipt as a K6 observation.
    prior, digest = save("legacy.json", dict(settings, head_group="Legacy-K8"))
    legacy = [prior if x == path else digest if x == pin else x for x in common]
    monkeypatch.setattr(sys, "argv", legacy + ["--policy", "sync_rollback_full",
                                                "--output-dir", str(tmp_path / "legacy")])
    with pytest.raises(SystemExit):
        runner.main()
    receipts = {}
    for arm in ("probe_only", "semantic_only", "sync_holdback_no_trunc", "sync_rollback_full"):
        dest = tmp_path/arm
        monkeypatch.setattr(sys, "argv", common + ["--policy", arm, "--output-dir", str(dest),
                                                 "--probe-ckpt", probe])
        runner.main()
        info = json.loads((dest/"run_summary.json").read_text())
        assert info["frozen_protocol_sha256"] == pin
        assert info["ddev_parameter_receipts"]["s"]["high"] > 1
        assert info["uncalibrated_default_fallback_count"] == 1
        rows = [json.loads(line) for line in (dest/"turn_audit.jsonl").read_text().splitlines()]
        receipts[arm] = {"s": rows}
        if arm == "sync_rollback_full":
            assert rows[0]["accepted_text"] == "译" and rows[0]["raw_draft_text"] == "译文"
    schedules = fixed_schedules(receipts, {"s": "group"})
    schedule, schedule_hash = save("schedules.json", schedules)
    for arm in receipts:
        dest = tmp_path/("fixed_"+arm)
        monkeypatch.setattr(sys, "argv", common + ["--policy", "fixed_holdback", "--output-dir", str(dest),
                          "--fixed-schedules-json", schedule, "--fixed-schedule-arm", arm,
                          "--fixed-schedules-sha256", schedule_hash])
        runner.main()
        info = json.loads((dest/"run_summary.json").read_text())
        assert info["fixed_schedule_sha256"] == schedule_hash
        assert info["fixed_schedule_name"] == "Fixed@" + arm
        assert info["total_planned_old_frames"] == info["final_turn_received_old_frames"]
        assert info["total_actual_resubmitted_old_frames"] == receipts[arm]["s"][1]["actual_resubmitted_old_frames"]


@pytest.mark.parametrize("policy", ["probe_only", "pre_decode_c2", "repeated_input_c2"])
def test_adaptive_carry_and_drain(policy, monkeypatch):
    import stage01.run_stage1_streaming as streaming

    monkeypatch.setattr(streaming, "acoustic_plan", lambda *_: pytest.fail("legacy plan reused"))
    requests = iter([0, 35, 23])

    def predict(p):
        assert p.shape == (1, 3, 40) and p.dtype == np.float32
        return [next(requests)]

    model = _FakeStreamingModel()
    _, turns = stream_single_utterance(
        model, np.zeros(3*15360 + 320, dtype=np.float32), utt_id="adaptive", tgt_lang="zh",
        policy=policy, chunk_ms=960, probe=_TailTruncationProbe(), natural_end=False,
        acoustic_detector=SimpleNamespace(mode="balanced", predict=predict))
    assert [t["R_frames"] for t in turns] == [0, 35, 23, 0]
    assert [t["actual_resubmitted_old_frames"] for t in turns] == [0, 0, 35, 23]
    assert [t["adaptive_active"] for t in turns] == [False, True, True, False]
    assert turns[0]["cut_in_unfinished_word"] and not turns[-1]["end_of_speech_prompt"]
    full, kept = [48, 48, 83, 24], [48, 13, 60, 24]
    assert [t["llm_draft_frames"] for t in turns] == (kept if policy == "pre_decode_c2" else full)
    assert model.committed_audio_frames == (full if policy == "repeated_input_c2" else kept)


@pytest.mark.parametrize("policy", ["sync_holdback_no_trunc", "sync_rollback_full", "selective_retain"])
def test_adaptive_without_ch1_prescreen(policy):
    class CleanProbe:
        def predict_probs(self, raw):
            z = torch.zeros(1, raw.shape[1])
            return z, z, torch.ones_like(z)

    requests = iter([23])
    _, turns = stream_single_utterance(
        _SemanticStreamingModel(), np.zeros(15360 + 320, dtype=np.float32),
        utt_id="adaptive", tgt_lang="zh", policy=policy, chunk_ms=960,
        probe=CleanProbe(), observer=object(), enable_external_tail_truncation=policy == "sync_rollback_full",
        acoustic_detector=SimpleNamespace(mode="balanced", predict=lambda _: [next(requests)]))
    first, last = turns
    assert not first["cut_in_unfinished_word"] and first["adaptive_active"]
    assert first["a_frames"] == first["adaptive_requested_frames"] == 23
    assert last["actual_resubmitted_old_frames"] == first["R_frames"]
    if policy == "selective_retain":
        # The existing high-confidence anticipation rule can release this tail.
        assert first["R_frames"] == 0
    else:
        assert first["R_frames"] >= 23
    assert last["R_frames"] == last["adaptive_requested_frames"] == 0


def test_adaptive_cli_defaults_and_controls(monkeypatch, tmp_path):
    import stage01.run_stage1_streaming as streaming

    path = tmp_path / "probe.pt"
    path.write_bytes(b"fixture")
    args = SimpleNamespace(policy="probe_only", frozen_protocol_json="", acoustic_mode=None,
                           acoustic_model_dir=tmp_path, chunk_ms=None, probe_trigger=.5,
                           max_retain_frames=35, probe_ckpt=str(path))
    with pytest.raises(ValueError, match="frozen C2"):
        streaming.configure_acoustics(args)
    monkeypatch.setattr(streaming, "C2_SHA256", streaming.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(streaming, "AcousticDetector", lambda folder, mode: (folder, mode))
    assert streaming.configure_acoustics(args) == (tmp_path, "balanced") and args.chunk_ms == 960
    args.acoustic_model_dir = None
    for policy in ("semantic_only", "fixed_holdback", "mfa_word_holdback", "no_retain"):
        args.policy = policy
        assert streaming.configure_acoustics(args) is None
    args.policy = "probe_only"
    args.frozen_protocol_json = "frozen"
    assert streaming.configure_acoustics(args) is None
    args.acoustic_mode = "balanced"
    with pytest.raises(ValueError, match="unfrozen"):
        streaming.configure_acoustics(args)

def test_adaptive_selective_protects_tail_without_anticipation():
    class QuietDraft(_FakeStreamingModel):
        def draft_turn(self, *args, **kwargs):
            draft = super().draft_turn(*args, **kwargs)
            draft.draft_to_audio_attn = torch.zeros(1, draft.num_audio_frames_in_turn)
            draft.draft_to_audio_attn[0, -1] = 1
            return draft

    _, turns = stream_single_utterance(
        QuietDraft(), np.zeros(15360 + 320, dtype=np.float32), utt_id="tail", tgt_lang="zh",
        policy="selective_retain", chunk_ms=960, probe=_TailTruncationProbe(), observer=object(),
        acoustic_detector=SimpleNamespace(mode="balanced", predict=lambda _: [23]))
    assert turns[0]["R_frames"] == turns[1]["actual_resubmitted_old_frames"] == 23


class _EmptyTurns(_FakeStreamingModel):
    def __init__(self, empty):
        super().__init__()
        self.empty = empty
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "译" if ids else "")
        self.starts = []

    def init_streaming_state(self, lang):
        return SimpleNamespace(turn_index=0)

    def encode_speech_with_raw_states(self, context_wav, cur_samples):
        # Encode absolute frame numbers to detect dropped, permuted and duplicate audio.
        frames = torch.tensor(context_wav[-cur_samples::320]).reshape(1, -1, 1)
        return frames, frames

    def draft_turn(self, state, adapted_speech_embeds, source_frame_start, **kwargs):
        i = len(self.starts)
        self.starts.append(source_frame_start)
        assert state.turn_index == i
        assert adapted_speech_embeds[0, :, 0].tolist() == list(
            range(source_frame_start, source_frame_start + adapted_speech_embeds.shape[1]))
        out = super().draft_turn(state, adapted_speech_embeds)
        if i in self.empty:
            out.draft_token_ids = []
            out.draft_token_probs = []
            out.stop_reason.value = "eos"
        return out

    def commit_turn(self, state, **kwargs):
        super().commit_turn(**kwargs)
        state.turn_index += 1


def test_defer_empty_defaults_on_for_new_runs_and_off_for_frozen_runs():
    from stage01.run_stage1_streaming import _defer_empty_default

    assert _defer_empty_default(None) is True
    assert _defer_empty_default(None, frozen=True) is False
    assert _defer_empty_default(False) is False
    assert _defer_empty_default(True, frozen=True) is True


def test_empty_carries_prior_tail_and_consecutive_chunks_once():
    model = _EmptyTurns({1, 2})
    wav = np.repeat(np.arange(4*48+3, dtype=np.float32), 320)
    inst, turns = stream_single_utterance(
        model, wav, utt_id="carry", tgt_lang="zh", policy="probe_only", chunk_ms=960,
        probe=_TailTruncationProbe(),
        acoustic_detector=SimpleNamespace(mode="balanced", predict=lambda p: [10]))
    assert model.starts == [0, 38, 38, 38, 182]
    assert model.committed_audio_frames == [38, 144, 13]
    assert [t["deferred_empty_frames"] for t in turns] == [0, 58, 106, 0, 0]
    assert [t["R_frames"] for t in turns] == [10, 58, 106, 10, 0]
    assert [t["actual_resubmitted_old_frames"] for t in turns] == [0, 10, 58, 106, 10]
    assert [t["policy_retain_frames"] for t in turns] == [10, 10, 10, 10, 0]
    assert inst["delays"] == [960, 3840, 3900]


def test_fixed_empty_is_separate_from_legacy_fixed():
    wav = np.repeat(np.arange(98, dtype=np.float32), 320)
    for mode, expected in [(None, [20, 20, 0]), (False, [20, 20, 0]), (True, [48, 96, 0])]:
        model = _EmptyTurns({0, 1})
        _, turns = stream_single_utterance(
            model, wav, utt_id="fixed", tgt_lang="zh", policy="fixed_holdback",
            chunk_ms=960, fixed_quotas=[20, 20], defer_empty=mode)
        assert [t["R_frames"] for t in turns] == expected
        assert sum(model.committed_audio_frames) == 98
        if mode:
            assert model.committed_audio_frames == [98]
            assert turns[-1]["actual_resubmitted_old_frames"] == 96


def test_new_fixed_run_defers_without_explicit_quotas():
    model = _EmptyTurns({0})
    wav = np.repeat(np.arange(96, dtype=np.float32), 320)
    _, turns = stream_single_utterance(
        model, wav, utt_id="new", tgt_lang="zh", policy="fixed_holdback",
        chunk_ms=960, fixed_mean_frames=18)
    assert model.committed_audio_frames == [96]
    assert turns[0]["policy_retain_frames"] == 18
    assert turns[0]["R_frames"] == turns[1]["actual_resubmitted_old_frames"] == 48


def test_full_truncation_defers_even_with_a_nonempty_draft(monkeypatch):
    import stage01.run_stage1_streaming as streaming
    original = streaming.coordinate_semantic_turn

    def reject_first(*args, **kwargs):
        result = original(*args, **kwargs)
        if not kwargs["final"]:
            result.update(accepted_prefix=[], truncated_suffix=list(kwargs["draft_ids"]))
        return result

    monkeypatch.setattr(streaming, "coordinate_semantic_turn", reject_first)
    model = _SemanticStreamingModel()
    _, turns = stream_single_utterance(
        model, np.zeros(15360+320, dtype=np.float32), utt_id="reject", tgt_lang="zh",
        policy="sync_rollback_v2", chunk_ms=960, probe=_TailTruncationProbe(),
        observer=object(), enable_external_tail_truncation=True,
        acoustic_detector=SimpleNamespace(mode="balanced", predict=lambda _: [8]))
    first, last = turns
    assert first["all_draft_truncated"] and not first["immediate_eos_wait"]
    assert first["coverage_state"]["R_frames"] == first["R_frames"] == 48
    assert first["keep_audio_frames"] == first["consumed_audio_frontier"] == 0
    assert last["actual_resubmitted_old_frames"] == 48 and last["R_frames"] == 0
    assert model.committed_audio_frames == [49]


def test_continuous_empty_over_whisper_window():
    model = _EmptyTurns(set(range(32)))
    wav = np.repeat(np.arange(32*48+1, dtype=np.float32), 320)
    _, turns = stream_single_utterance(
        model, wav, utt_id="long", tgt_lang="zh", policy="fixed_holdback",
        chunk_ms=960, fixed_mean_frames=20, defer_empty=True)
    assert model.starts == [0]*33
    assert model.committed_audio_frames == [1537]
    assert turns[-1]["actual_resubmitted_old_frames"] == 1536
    assert turns[-1]["R_frames"] == 0


@pytest.mark.parametrize("natural_end", [True, False])
def test_final_empty_drains_without_writing_an_empty_turn(natural_end):
    model = _EmptyTurns({0, 1})
    wav = np.repeat(np.arange(51, dtype=np.float32), 320)
    inst, turns = stream_single_utterance(
        model, wav, utt_id="end", tgt_lang="zh", policy="fixed_holdback",
        chunk_ms=960, fixed_mean_frames=20, defer_empty=True, natural_end=natural_end)
    assert not model.committed_audio_frames
    assert turns[-1]["drained_empty_frames"] == 51
    assert turns[-1]["actual_resubmitted_old_frames"] == 48
    assert turns[-1]["R_frames"] == turns[-1]["keep_audio_frames"] == 0
    assert inst["prediction"] == "" and not inst["delays"]


@pytest.mark.parametrize("active,expected", [(True, [2, 3]), (False, [])])
def test_empty_speech_guard_and_reset(active, expected):
    class Activity:
        def predict_probs(self, raw):
            activity = torch.full((1, raw.shape[1]), float(active))
            return activity, activity, activity

    class Model(_EmptyTurns):
        def draft_turn(self, *args, recover_empty=False, **kwargs):
            if recover_empty:
                calls.append(len(self.starts))
            return super().draft_turn(*args, **kwargs)

    calls = []
    model = Model({0, 1, 2, 4, 5})
    wav = np.repeat(np.arange(7*48, dtype=np.float32), 320)
    _, ts = stream_single_utterance(model, wav, utt_id="gap", tgt_lang="zh", policy="fixed_holdback",
                                    chunk_ms=960, fixed_mean_frames=0, wait_probe=Activity(),
                                    empty_wait_turns=2)
    assert calls == expected
    assert [t["empty_streak_before"] for t in ts] == [0, 1, 2, 3, 0, 1, 2]
    assert ts[3]["actual_resubmitted_old_frames"] == 144
    assert not ts[-1]["recovery_enabled"]


@pytest.mark.parametrize("recover,final,margin,expected", [
    (False, False, .3, []), (True, True, .3, []), (True, False, 1., []), (True, False, .3, [7])])
def test_first_stop_only_keeps_raw_probability(recover, final, margin, expected):
    model = _build_tiny_backbone()
    state = model.init_streaming_state("zh")
    original = model.llm.forward
    calls = []

    def forward(*args, **kwargs):
        output = original(*args, **kwargs)
        scores = output.logits[:, -1]
        scores.fill_(-100.)
        scores[0, 2] = margin
        scores[0, 7] = 0.
        calls.append(1)
        return output

    model.llm.forward = forward
    out = model.draft_turn(state, torch.zeros((1, 6, 64)), recover_empty=recover,
                           max_new_tokens=4, is_final_turn=final, recovery_stop_ceiling=.60)
    assert out.draft_token_ids == expected
    assert out.initial_stop_overridden == bool(expected)
    assert len(calls) == 1 + len(expected)
    assert out.first_step_stop_prob == pytest.approx(1 / (1 + np.exp(-margin)))
    if expected:
        assert out.draft_token_probs[0] == pytest.approx(1 / (1 + np.exp(margin)))


def test_recovery_cannot_override_frozen_or_missing_activity():
    from stage01.run_stage1_streaming import _recovery_thresholds, _wait_limit

    assert _wait_limit(None, False, object(), object(), None) == 0
    assert _wait_limit(None, True, object(), object(), None) == 0
    assert _wait_limit(None, True, None, object(), None) == 0
    assert _recovery_thresholds(.60, .05) == (.60, .05)
    for stop, candidate in [(1.01, .05), (.60, -0.01), (float("nan"), .05)]:
        with pytest.raises(ValueError):
            _recovery_thresholds(stop, candidate)
    assert _wait_limit(0, True, object(), object(), None) == 0
    for limit, defer, probe in [(2, False, object()), (2, True, None), (-1, True, object())]:
        with pytest.raises(ValueError):
            _wait_limit(limit, defer, None, probe, None)


def test_recent_speech_guard_ignores_stale_audio_and_punctuation():
    class Activity:
        def predict_probs(self, raw):
            z = torch.zeros((1, raw.shape[1]))
            z[0, :8] = 1.
            return z, z, z

    model = _EmptyTurns({0, 1, 2, 4, 5})
    model.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "，" if ids else "")
    wav = np.repeat(np.arange(6*48, dtype=np.float32), 320)
    _, turns = stream_single_utterance(
        model, wav, utt_id="stale", tgt_lang="zh", policy="no_retain",
        chunk_ms=960, wait_probe=Activity(), empty_wait_turns=2)
    assert turns[2]["recent_active_frames"] == 0
    assert not turns[2]["recovery_enabled"]
    assert turns[4]["empty_streak_before"] == 4
    assert turns[4]["recovery_enabled"]
    assert not turns[5]["recovery_enabled"]


@pytest.mark.parametrize("options,trigger", [({}, False), ({"empty_wait_turns": 4}, True)])
def test_recovery_requires_explicit_opt_in(options, trigger):
    class Activity:
        def predict_probs(self, raw):
            activity = torch.ones((1, raw.shape[1]))
            return activity, activity, activity

    model = _EmptyTurns({0, 1, 2, 3})
    wav = np.repeat(np.arange(6*48, dtype=np.float32), 320)
    _, turns = stream_single_utterance(
        model, wav, utt_id="patience", tgt_lang="zh", policy="no_retain",
        chunk_ms=960, wait_probe=Activity(), **options)
    if not trigger:
        assert all("empty_wait_turns" not in t for t in turns)
        return
    assert [t["recovery_enabled"] for t in turns] == [False, False, False, False, True, False]
    assert turns[4]["recovery_stop_ceiling"] == .50
    assert turns[4]["recovery_candidate_floor"] == .05


@pytest.mark.parametrize("empty, expected", [(set(), 35), ({0}, 48)])
def test_fixed_controller_charges_final_carry_once(monkeypatch, empty, expected):
    import stage01.run_stage1_streaming as runner

    controller = runner.FixedBudgetHoldbackController(mean_retain_frames=46)
    monkeypatch.setattr(runner, "FixedBudgetHoldbackController", lambda **kw: controller)
    wav = np.repeat(np.arange(96, dtype=np.float32), 320)
    _, turns = stream_single_utterance(_EmptyTurns(empty), wav, utt_id="cap", tgt_lang="zh",
                                       policy="fixed_holdback", chunk_ms=960, fixed_mean_frames=46)
    assert turns[0]["policy_retain_frames"] == 35
    assert turns[1]["actual_resubmitted_old_frames"] == expected
    assert controller.total_actual_resubmitted_frames == expected
    assert controller._credit_balance == 46 - expected


@pytest.mark.parametrize("context", [-1, 15000])
def test_long_recording_all_final_sample_residues(context):
    # Keep real slice selection and runner continuity checks. Mock the neural layers only.
    model = _FakeStreamingModel()
    model.whisper_left_context_ms = context
    model.whisper_padding_mask = model.whisper_do_normalize = False
    model.dtype = torch.float32
    model.speech_adapter = torch.nn.Identity()
    model.speech_encoder = lambda **kw: SimpleNamespace(last_hidden_state=torch.zeros(1, 1500, 1))
    model.encode_speech_with_raw_states = WhisperQwenSTModel.encode_speech_with_raw_states.__get__(model)
    seen = []

    def features(wav, **kw):
        seen.append((int(wav[0]), int(wav[-1])))
        return SimpleNamespace(input_features=torch.zeros(1, 1, 1))

    model.feature_extractor = features
    cursor = 32 * 15360
    wav = np.arange(cursor+320, dtype=np.float32)
    for tail in range(1, 321):
        _, rows = stream_single_utterance(model, wav[:cursor+tail], utt_id="short", tgt_lang="zh",
                                         policy="fixed_holdback", chunk_ms=960, fixed_mean_frames=18,
                                         defer_empty=True)
        last = rows[-1]
        start, end = seen[-1]
        assert start % 320 == 0 and end == cursor+tail-1
        assert start == last["encoder_start_sample"]
        assert last["raw_slice_start_sample"] == cursor-18*320
        assert last["actual_resubmitted_old_frames"] == 18 and last["R_frames"] == 0

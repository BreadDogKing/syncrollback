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
            attention[0, min(4, frame_count - 1)] = 1.0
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


@pytest.mark.parametrize("policy", ["probe_only", "pre_decode_c2", "repeated_input_c2"])
def test_adaptive_carry_and_drain(policy):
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


def test_adaptive_cli_defaults_and_controls(monkeypatch, tmp_path):
    import stage01.run_stage1_streaming as streaming

    path = tmp_path / "probe.pt"
    path.write_bytes(b"fixture")
    args = SimpleNamespace(policy="probe_only", acoustic_mode=None,
                           acoustic_model_dir=tmp_path, chunk_ms=None, disable_external_truncation=False,
                           max_retain_frames=35, probe_ckpt=str(path))
    with pytest.raises(ValueError, match="frozen C2"):
        streaming.configure_acoustics(args)
    monkeypatch.setattr(streaming, "C2_SHA256", streaming.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(streaming, "AcousticDetector", lambda folder, mode: (folder, mode))
    assert streaming.configure_acoustics(args) == (tmp_path, "balanced") and args.chunk_ms == 960
    args.acoustic_model_dir = None
    for policy in ("fixed_holdback", "repeated_input", "no_retain"):
        args.policy = policy
        assert streaming.configure_acoustics(args) is None
    args.acoustic_mode = "balanced"
    args.disable_external_truncation = True
    with pytest.raises(ValueError, match="Fixed controls"):
        streaming.configure_acoustics(args)
    args.policy = "selective_retain"
    args.acoustic_mode = "legacy"
    args.chunk_ms = None
    assert streaming.configure_acoustics(args) is None and args.chunk_ms == 1000


def test_adaptive_selective_protects_tail_without_anticipation():
    class QuietDraft(_FakeStreamingModel):
        def draft_turn(self, *args, **kwargs):
            draft = super().draft_turn(*args, **kwargs)
            draft.draft_to_audio_attn = torch.zeros(1, draft.num_audio_frames_in_turn)
            draft.draft_to_audio_attn[0, -1] = 1
            return draft

    _, turns = stream_single_utterance(
        QuietDraft(), np.zeros(15360 + 320, dtype=np.float32), utt_id="tail", tgt_lang="zh",
        policy="selective_retain", chunk_ms=960, enable_external_tail_truncation=False,
        probe=_TailTruncationProbe(), observer=object(),
        acoustic_detector=SimpleNamespace(mode="balanced", predict=lambda _: [23]))
    assert turns[0]["R_frames"] == turns[1]["actual_resubmitted_old_frames"] == 23


@pytest.mark.parametrize("policy,retained", [
    ("no_retain", 0), ("fixed_holdback", 8), ("repeated_input", 8), ("selective_retain", 23),
])
def test_adaptive_shared_text_boundary_preserves_control_budgets(policy, retained):
    class CleanProbe:
        def predict_probs(self, raw):
            z = torch.zeros(1, raw.shape[1])
            return z, z, torch.ones_like(z)

    requests = iter([23])
    _, turns = stream_single_utterance(
        _TailTruncationModel(), np.zeros(15360 + 320, dtype=np.float32),
        utt_id="adaptive", tgt_lang="zh", policy=policy, chunk_ms=960,
        probe=CleanProbe(), observer=object(), fixed_mean_frames=8,
        acoustic_detector=SimpleNamespace(mode="balanced", predict=lambda _: [next(requests)]))
    first, last = turns
    assert not first["cut_in_unfinished_word"] and first["adaptive_active"]
    assert first["adaptive_requested_frames"] == 23
    assert first["accepted_tokens"] == 1 and first["external_rule_truncated"]
    assert last["actual_resubmitted_old_frames"] == first["R_frames"]
    if policy == "selective_retain":
        assert first["R_frames"] >= retained
    else:
        assert first["R_frames"] == retained
    assert last["R_frames"] == last["adaptive_requested_frames"] == 0


def test_adaptive_tiny_backbone_receives_odd_tail_at_cropped_end(tmp_path):
    from proposed_modules.word_completeness_probe import WordCompletenessProbe

    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    path = tmp_path / "crop.wav"
    sf.write(str(path), np.zeros(15360 + 480, dtype=np.float32), 16000)
    detector = SimpleNamespace(mode="balanced", digests={}, predict=lambda _: [23])
    out = tmp_path / "adaptive"
    summary = run_stage1_dataset(
        model, [{"id": "crop", "wav_path": str(path), "natural_end": False}],
        output_dir=out, tgt_lang="zh", policy="probe_only", chunk_ms=960, max_new_tokens=3,
        probe=WordCompletenessProbe(encoder_dim=32).eval(), acoustic_detector=detector)
    first, last = map(json.loads, (out / "turn_audit.jsonl").read_text().splitlines())
    assert summary["acoustic_mode"] == "balanced"
    assert summary["total_actual_resubmitted_old_frames"] == 23
    assert last["actual_resubmitted_old_frames"] == first["R_frames"] == 23
    assert last["llm_draft_frames"] == 25
    assert last["is_final_turn"] and not last["end_of_speech_prompt"] and last["R_frames"] == 0

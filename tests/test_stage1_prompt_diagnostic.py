import json
from pathlib import Path

import pytest

from stage01.prompt_diagnostic import build_prompt_diagnostic_report


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_run(
    output_dir: Path,
    manifest: list[dict],
    *,
    mode: str,
    predictions: list[str],
    final_eos: bool = True,
) -> None:
    _write_jsonl(
        output_dir / "instances.omnisteval.jsonl",
        [
            {"index": record["id"], "prediction": prediction}
            for record, prediction in zip(manifest, predictions)
        ],
    )
    audits = []
    for record in manifest:
        audits.extend(
            [
                {
                    "utt_id": record["id"],
                    "turn_idx": 0,
                    "is_final_turn": False,
                    "model_emitted_eos": False,
                    "stop_reason": "max_tokens",
                },
                {
                    "utt_id": record["id"],
                    "turn_idx": 1,
                    "is_final_turn": True,
                    "model_emitted_eos": final_eos,
                    "stop_reason": "eos" if final_eos else "end_of_stream",
                },
            ]
        )
    _write_jsonl(output_dir / "turn_audit.jsonl", audits)
    (output_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "policy": "no_retain",
                "tgt_lang": "zh",
                "chunk_ms": 1000,
                "num_utterances": len(manifest),
                "streaming_prompt_mode": mode,
            }
        ),
        encoding="utf-8",
    )


def _prepare_split(root: Path, name: str, manifest: list[dict]) -> None:
    manifest_path = root / f"{name}.jsonl"
    _write_jsonl(manifest_path, manifest)
    _write_run(
        root / name / "standard",
        manifest,
        mode="standard",
        predictions=["我们讨论能源与气候变化。", "这确实很重要。"],
    )
    _write_run(
        root / name / "new_speech_only",
        manifest,
        mode="new_speech_only",
        predictions=["我们讨论能源与气候变化。", "这确实很重要。"],
    )


def test_prompt_diagnostic_reports_matched_quality_repetition_and_manual_rows(tmp_path):
    sanity = [
        {"id": "utt_0", "source_text": "energy and climate", "target_text": "我们讨论能源与气候变化。"},
        {"id": "utt_1", "source_text": "important", "target_text": "这确实很重要。"},
    ]
    holdout = [
        {"id": "utt_2", "source_text": "more speech", "target_text": "这是另一段新的语音内容。"},
        {"id": "utt_3", "source_text": "short speech", "target_text": "还需要继续验证。"},
    ]
    _prepare_split(tmp_path, "sanity", sanity)
    _prepare_split(tmp_path, "holdout20", holdout)

    report = build_prompt_diagnostic_report(
        sanity_manifest=tmp_path / "sanity.jsonl",
        holdout_manifest=tmp_path / "holdout20.jsonl",
        run_root=tmp_path,
    )

    assert report["status"] == "awaiting_manual_review"
    assert report["splits"]["sanity"]["complete"] is True
    assert report["splits"]["holdout20"]["new_speech_only"]["samples"] == 2
    assert report["splits"]["sanity"]["new_speech_only"]["empty_predictions"] == 0
    assert len(report["per_utterance"]) == 4
    assert all("source_text" in row and "target_text" in row for row in report["per_utterance"])


def test_prompt_diagnostic_rejects_final_turn_without_eos(tmp_path):
    manifest = [{"id": "utt_0", "source_text": "test", "target_text": "测试。"}]
    manifest_path = tmp_path / "sanity.jsonl"
    _write_jsonl(manifest_path, manifest)
    _write_run(
        tmp_path / "sanity" / "standard",
        manifest,
        mode="standard",
        predictions=["测试。"],
        final_eos=False,
    )
    _write_run(
        tmp_path / "sanity" / "new_speech_only",
        manifest,
        mode="new_speech_only",
        predictions=["测试。"],
    )

    with pytest.raises(ValueError, match="final EOS"):
        build_prompt_diagnostic_report(
            sanity_manifest=manifest_path,
            holdout_manifest=manifest_path,
            run_root=tmp_path,
        )


def _prepare_acoustic_diagnostic(root):
    from stage01.acoustic_diagnostic import ACOUSTIC_CONDITIONS

    sanity = [{"id": "s0", "source_text": "hello", "target_text": "你好。"}]
    holdout = [{"id": "h0", "source_text": "world", "target_text": "世界。"}]
    _write_jsonl(root / "sanity.jsonl", sanity)
    _write_jsonl(root / "holdout.jsonl", holdout)
    for name, config in ACOUSTIC_CONDITIONS.items():
        output = root / name
        _write_run(output, sanity + holdout, mode="standard", predictions=["你好。", "世界。"])
        path = output / "run_summary.json"
        summary = json.loads(path.read_text())
        summary.update(config)
        path.write_text(json.dumps(summary))


def test_acoustic_diagnostic_keeps_splits_and_checks_all_factor_settings(tmp_path):
    from stage01.acoustic_diagnostic import build_acoustic_diagnostic_report

    _prepare_acoustic_diagnostic(tmp_path)
    report = build_acoustic_diagnostic_report(
        sanity_manifest=tmp_path / "sanity.jsonl",
        holdout_manifest=tmp_path / "holdout.jsonl",
        run_root=tmp_path,
    )
    assert report["status"] == "awaiting_manual_review"
    assert len(report["conditions"]) == 8
    assert len(report["per_utterance"]) == 16
    assert report["conditions"]["mask_window"]["config"]["whisper_left_context_ms"] == 0
    assert report["conditions"]["baseline"]["splits"]["sanity"]["samples"] == 1

    path = tmp_path / "mask" / "run_summary.json"
    summary = json.loads(path.read_text())
    summary["whisper_padding_mask"] = False
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="whisper_padding_mask"):
        build_acoustic_diagnostic_report(
            sanity_manifest=tmp_path / "sanity.jsonl",
            holdout_manifest=tmp_path / "holdout.jsonl",
            run_root=tmp_path,
        )

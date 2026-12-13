"""Verify one 960 ms En→Zh no-retain gate split against its matched anchor."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import soundfile

from stage01.prompt_diagnostic import _read_jsonl, _repeated_cjk_phrases, _score_mode


SAMPLE_RATE = 16000
CHUNK_SAMPLES = 15360
SAMPLES_PER_FRAME = 320
SPLIT_SECTIONS = {"sanity15": slice(0, 15), "holdout20": slice(15, 35)}


def _manifest_extents(records: list[dict]) -> list[int]:
    infos = {}
    lengths = []
    for row in records:
        path = row["wav_path"]
        if path not in infos:
            infos[path] = soundfile.info(path)
        info = infos[path]
        offset, duration = row["offset_sec"], row["duration_sec"]
        if not (math.isfinite(offset) and math.isfinite(duration) and offset >= 0 and duration > 0):
            raise ValueError(f"{row['id']}: invalid WAV extent")
        start = round(offset * SAMPLE_RATE)
        size = round(duration * SAMPLE_RATE)
        if (info.samplerate != SAMPLE_RATE or info.channels != 1 or size < 1
                or start + size > info.frames):
            raise ValueError(f"{row['id']}: WAV extent must fit the original 16 kHz mono audio")
        lengths.append(size)
    return lengths


def _end_samples(size: int) -> list[int]:
    return [*range(CHUNK_SAMPLES, size, CHUNK_SAMPLES), size]


def _check_fields(actual: dict, expected: dict, context: str) -> None:
    for field, value in expected.items():
        observed = actual.get(field)
        if field not in actual or observed != value or (type(value) is bool and observed is not value):
            raise ValueError(f"{context}: incompatible {field}: expected {value!r}, got {observed!r}")


def _check_time(observed: float, expected: float, context: str) -> None:
    if (type(observed) not in (int, float)
            or not math.isclose(observed, expected, rel_tol=0, abs_tol=1e-6)):
        raise ValueError(f"{context}: expected {expected!r}, got {observed!r}")


def _read_arm(
    root: Path, records: list[dict], schedules: list[list[int]], adapter: str | None, cap: int,
) -> list[dict]:
    num_turns = sum(map(len, schedules))
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    _check_fields(summary, {
        "policy": "no_retain", "tgt_lang": "zh", "streaming_prompt_mode": "standard",
        "chunk_ms": 960, "max_new_tokens": cap, "whisper_padding_mask": False,
        "whisper_left_context_ms": 0, "whisper_do_normalize": True,
        "external_tail_truncation_enabled": False, "num_utterances": len(records),
        "num_total_turns": num_turns, "num_non_final_turns": num_turns - len(records),
        "total_actual_resubmitted_old_frames": 0, "final_turn_received_old_frames": 0,
        "multiturn_adapter_dir": adapter,
    }, str(root))
    predictions = _read_jsonl(root / "instances.omnisteval.jsonl")
    if [row.get("index") for row in predictions] != [row["id"] for row in records]:
        raise ValueError(f"{root}: prediction coverage/order mismatch")
    turns = _read_jsonl(root / "turn_audit.jsonl")
    if len(turns) != num_turns:
        raise ValueError(f"{root}: incomplete or extra turn ledger")

    audit_index = 0
    for record, schedule, prediction in zip(records, schedules, predictions):
        kept = []
        start = char_cursor = 0
        for turn_index, end in enumerate(schedule):
            actual = turns[audit_index]
            context = f"{root}/{record['id']} turn {turn_index}"
            frames = max(1, round((end - start) / SAMPLES_PER_FRAME))
            _check_fields(actual, {
                "utt_id": record["id"], "turn_idx": turn_index, "policy": "no_retain",
                "is_final_turn": turn_index == len(schedule) - 1,
                "num_audio_frames_in_turn": frames, "committed_audio_frames": frames,
                "planned_retain_frames": 0, "actual_resubmitted_old_frames": 0,
                "external_rule_truncated": False,
            }, context)
            _check_time(actual.get("chunk_start_ms"), start / 16, f"{context} chunk_start_ms")
            _check_time(actual.get("chunk_end_ms"), end / 16, f"{context} chunk_end_ms")
            if actual.get("stop_reason") != "eos" or actual.get("model_emitted_eos") is not True:
                raise ValueError(f"{context}: natural EOS missing")
            count = actual.get("raw_draft_tokens")
            if type(count) is not int or not 0 <= count < cap or actual.get("accepted_tokens") != count:
                raise ValueError(f"{context}: invalid token count or raw/accepted drift")
            text = actual.get("accepted_text")
            if (not isinstance(text, str) or actual.get("char_start") != char_cursor
                    or actual.get("char_end") != char_cursor + len(text)):
                raise ValueError(f"{context}: invalid prediction reconstruction ledger")
            kept.append(text)
            char_cursor += len(text)
            start = end
            audit_index += 1
        if prediction.get("prediction") != "".join(kept).strip():
            raise ValueError(f"{root}/{record['id']}: prediction reconstruction failed")
        _check_time(prediction.get("source_length"), schedule[-1] / 16,
                    f"{root}/{record['id']} source_length")
    return predictions


def verify_split(
    manifest: Path, split: str, base: Path, candidate: Path, adapter: Path, max_new_tokens: int,
) -> dict:
    if split not in SPLIT_SECTIONS or type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("Expected the declared 15+20 split and positive decode cap")
    if base.resolve() == candidate.resolve():
        raise ValueError("Matched arms must have separate result directories")
    complete_manifest = _read_jsonl(manifest)
    ids = [row.get("id") for row in complete_manifest]
    if len(ids) != 35 or not all(isinstance(uid, str) and uid for uid in ids) or len(set(ids)) != 35:
        raise ValueError("Expected the original 35 unique manifest rows")
    records = complete_manifest[SPLIT_SECTIONS[split]]
    extents = _manifest_extents(records)
    schedules = [_end_samples(size) for size in extents]
    before = _read_arm(base, records, schedules, None, max_new_tokens)
    after = _read_arm(candidate, records, schedules, str(adapter), max_new_tokens)
    base_metrics, candidate_metrics = (_score_mode(records, arm) for arm in (before, after))
    if any(not math.isfinite(metrics[key]) for metrics in (base_metrics, candidate_metrics)
           for key in ("BLEU", "chrF")):
        raise ValueError("Nonfinite translation metric")
    passed = (candidate_metrics["empty_predictions"] == 0
              and candidate_metrics["repeated_cjk_6gram_utterances"] <= 1
              and candidate_metrics["BLEU"] >= base_metrics["BLEU"])
    return {
        "split": split,
        "status": "awaiting_omission_review" if passed else "automatic_gate_failed",
        "automatic_pass": passed, "protocol_frozen": False,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "base_path": str(base), "candidate_path": str(candidate), "adapter_path": str(adapter),
        "chunk_ms": 960, "max_new_tokens": max_new_tokens,
        "coverage": {"utterances": len(records), "turns_per_arm": sum(map(len, schedules)),
                     "short_final_turns": sum(size % CHUNK_SAMPLES != 0 for size in extents)},
        "base": base_metrics, "candidate": candidate_metrics,
        "per_utterance": [
            {"id": record["id"], "source": record["source_text"], "reference": record["target_text"],
             "before": anchor["prediction"], "after": adapted["prediction"],
             "after_repeated_cjk_6grams": _repeated_cjk_phrases(adapted["prediction"])}
            for record, anchor, adapted in zip(records, before, after)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=SPLIT_SECTIONS, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify_split(args.manifest, args.split, args.base, args.candidate, args.adapter, args.max_new_tokens)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"GATE_960MS {args.split} {report['status']}")
    if not report["automatic_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

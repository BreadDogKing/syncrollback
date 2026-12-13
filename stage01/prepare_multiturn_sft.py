#!/usr/bin/env python3
"""Build traced 1-second En→Zh SFT increments for the original probe records."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_CEILING
from difflib import SequenceMatcher
import hashlib
import importlib.metadata
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Sequence
import unicodedata


SAMPLE_RATE = 16000
TURN_SAMPLES = SAMPLE_RATE
RUNNER_MAX_TOKENS = 48
METHOD = "labse_simalign_itermax"
DISTORTION = 0.6
ALIGNER_LAYER = 8
TRAIN_FILE = "train.jsonl"
ALIGNMENT_FILE = "alignment.jsonl"
STATS_FILE = "token_lengths.json"
PROVENANCE_FILE = "provenance.json"


def resolve_audio_interval(row: dict, native_rate: int, file_frames: int) -> dict:
    """Mirror load_wav_segment's native slicing and 16 kHz resampled length."""
    offset, duration = row["offset_sec"], row["duration_sec"]
    if not (math.isfinite(offset) and offset >= 0 and math.isfinite(duration) and duration > 0):
        raise ValueError("invalid audio interval in manifest")
    start = round(offset * native_rate)
    requested_end = start + max(1, round(duration * native_rate))
    end = min(requested_end, file_frames)
    if not 0 <= start < end:
        raise ValueError("audio interval has no samples in WAV")
    return {
        "offset_sec": offset,
        "duration_sec": duration,
        "native_sample_rate": native_rate,
        "native_file_frames": file_frames,
        "native_start_sample": start,
        "native_requested_end_sample": requested_end,
        "native_end_sample": end,
        "segment_samples_16khz": max(1, round((end - start) * (SAMPLE_RATE / native_rate))),
    }


def _normalized_word(word: str) -> str:
    normalized = unicodedata.normalize("NFKC", word).casefold()
    if normalized in {"<unk>", "[unk]", "[bracketed]"}:
        return ""
    return "".join(char for char in normalized if char.isalnum())


def _same_text_mapping(source: list[str], timed: list[str]) -> list[list[int]]:
    """For identical normalized character streams, join split/merged word times."""
    mapping = []
    source_end = timed_end = 0
    timed_index = 0
    for word in source:
        source_start, source_end = source_end, source_end + len(word)
        indices = []
        while timed_index < len(timed) and timed_end < source_end:
            word_end = timed_end + len(timed[timed_index])
            if word_end > source_start:
                indices.append(timed_index)
            if word_end > source_end:
                break
            timed_index += 1
            timed_end = word_end
        mapping.append(indices)
    return mapping


def _matching_prefix(source: list[str], timed: list[str]) -> tuple[int, int]:
    common = 0
    for source_char, timed_char in zip("".join(source), "".join(timed)):
        if source_char != timed_char:
            break
        common += 1
    source_ends = list(accumulate(map(len, source)))
    timed_ends = list(accumulate(map(len, timed)))
    boundary = max((end for end in set(source_ends) & set(timed_ends) if end <= common), default=0)
    return sum(end <= boundary for end in source_ends), sum(end <= boundary for end in timed_ends)


def map_source_word_times(source_text: str, timed_words: Sequence[dict], total_samples: int) -> list[dict]:
    """Keep original source tokens; accept exact or split/merge-normalized time evidence only."""
    spans = list(re.finditer(r"\S+", source_text))
    if not spans or not timed_words:
        raise ValueError("word time map requires source text and timed words")
    timed_end_samples = []
    previous_end = Decimal(0)
    for word in timed_words:
        start, end = Decimal(str(word["start"])), Decimal(str(word["end"]))
        if not (start.is_finite() and end.is_finite() and 0 <= start <= end and end >= previous_end):
            raise ValueError(f"invalid word time: {word!r}")
        end_sample = int((end * SAMPLE_RATE).to_integral_value(rounding=ROUND_CEILING))
        if end_sample > total_samples:
            raise ValueError(f"word time exceeds audio segment: {word!r} ({end_sample}>{total_samples})")
        previous_end = end
        timed_end_samples.append(end_sample)

    source_keys = [_normalized_word(match.group()) for match in spans]
    timed_keys = [_normalized_word(word["word"]) for word in timed_words]
    source_keep = [index for index, key in enumerate(source_keys) if key]
    timed_keep = [index for index, key in enumerate(timed_keys) if key]
    source_compact = [source_keys[index] for index in source_keep]
    timed_compact = [timed_keys[index] for index in timed_keep]
    source_to_time: dict[int, list[int]] = {}
    matcher = SequenceMatcher(None, source_compact, timed_compact, autojunk=False)
    for tag, src_start, src_end, timed_start, timed_end in matcher.get_opcodes():
        src_section, timed_section = source_compact[src_start:src_end], timed_compact[timed_start:timed_end]
        if tag == "equal":
            blocks = [(src_start, src_end, timed_start, timed_end)]
        elif tag == "replace":
            left_src, left_timed = _matching_prefix(src_section, timed_section)
            right_src, right_timed = _matching_prefix(
                [word[::-1] for word in reversed(src_section[left_src:])],
                [word[::-1] for word in reversed(timed_section[left_timed:])],
            )
            blocks = [
                (src_start, src_start + left_src, timed_start, timed_start + left_timed),
                (src_end - right_src, src_end, timed_end - right_timed, timed_end),
            ]
        else:
            continue
        for src_left, src_right, timed_left, timed_right in blocks:
            groups = _same_text_mapping(source_compact[src_left:src_right], timed_compact[timed_left:timed_right])
            for src_index, group in enumerate(groups, src_left):
                source_to_time[source_keep[src_index]] = [timed_keep[timed_left + index] for index in group]

    return [
        {
            "text": match.group(),
            "char_span": list(match.span()),
            "timed_word_indices": indices,
            "end_sample": max((timed_end_samples[index] for index in indices), default=total_samples),
            "timing": "verified_manifest_word" if indices else "final_only_unmapped_source",
        }
        for source_index, match in enumerate(spans)
        for indices in [source_to_time.get(source_index, [])]
    ]


def _target_spans(target_text: str, segmenter: Any) -> list[tuple[int, int]]:
    pieces = list(segmenter.cut(target_text, cut_all=False))
    if "".join(pieces) != target_text:
        raise ValueError("target segmentation changed original text")
    spans = []
    cursor = 0
    for piece in pieces:
        end = cursor + len(piece)
        if piece and not piece.isspace():
            spans.append((cursor, end))
        cursor = end
    return spans


def build_turns(
    target_text: str,
    target_spans: Sequence[tuple[int, int]],
    source_end_samples: Sequence[int],
    alignment_pairs: Sequence[tuple[int, int]],
    total_samples: int,
) -> tuple[list[dict], list[dict]]:
    """Release the longest visible target prefix, without interpolating missing links."""
    if type(total_samples) is not int or total_samples < 1:
        raise ValueError("invalid audio sample count")
    if not source_end_samples or any(type(end) is not int or not 0 <= end <= total_samples for end in source_end_samples):
        raise ValueError("invalid source end samples")
    cursor = 0
    for start, end in target_spans:
        if not (cursor <= start < end <= len(target_text)) or target_text[cursor:start].strip():
            raise ValueError("target spans overlap or skip non-whitespace characters")
        cursor = end
    if not target_spans or target_text[cursor:].strip():
        raise ValueError("target spans do not cover the original text")

    links: list[list[int]] = [[] for _ in target_spans]
    seen = set()
    if not alignment_pairs:
        raise ValueError("empty alignment for nonempty bilingual sentence")
    for pair in alignment_pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"invalid alignment pair: {pair!r}")
        src_index, tgt_index = pair
        if not (
            type(src_index) is int and type(tgt_index) is int
            and 0 <= src_index < len(source_end_samples) and 0 <= tgt_index < len(links)
        ) or (src_index, tgt_index) in seen:
            raise ValueError(f"invalid or duplicate alignment pair: {pair!r}")
        seen.add((src_index, tgt_index))
        links[tgt_index].append(src_index)

    mapping = []
    release_sample = 0
    for (start, end), indices in zip(target_spans, links):
        ready = max((source_end_samples[index] for index in indices), default=total_samples)
        release_sample = max(release_sample, ready)
        mapping.append({
            "text": target_text[start:end],
            "char_span": [start, end],
            "direct_source_indices": sorted(indices),
            "ready_sample": ready,
            "release_sample": release_sample,
            "release_turn_index": (max(1, release_sample) - 1) // TURN_SAMPLES,
        })

    turns = []
    target_index = char_start = char_end = 0
    for turn_index, turn_start in enumerate(range(0, total_samples, TURN_SAMPLES)):
        end_sample = min(turn_start + TURN_SAMPLES, total_samples)
        is_final = end_sample == total_samples
        while target_index < len(mapping) and mapping[target_index]["release_sample"] <= end_sample:
            char_end = target_spans[target_index][1]
            target_index += 1
        if is_final:
            char_end = len(target_text)
        turns.append({
            "turn_index": turn_index,
            "end_sample": end_sample,
            "target_text": target_text[char_start:char_end],
            "is_final_turn": is_final,
        })
        char_start = char_end
    if target_index != len(mapping) or "".join(turn["target_text"] for turn in turns) != target_text:
        raise RuntimeError("internal target release invariant failed")
    return turns, mapping


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_hashes(path: Path, filenames: Sequence[str]) -> dict[str, str]:
    return {name: _file_sha256(path / name) for name in filenames if (path / name).is_file()}


def _dump(stream: Any, row: dict) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _audio_evidence(row: dict, soundfile: Any) -> dict:
    import numpy as np

    path = Path(row["wav_path"])
    with soundfile.SoundFile(path) as audio:
        interval = resolve_audio_interval(row, audio.samplerate, audio.frames)
        start, end = interval["native_start_sample"], interval["native_end_sample"]
        audio.seek(start)
        samples = audio.read(end - start, dtype="float32", always_2d=True)
        if samples.shape != (end - start, audio.channels):
            raise ValueError(f"short audio read: {path} at [{start},{end})")
        return {
            "wav_path": str(path),
            **interval,
            "native_channels": audio.channels,
            "native_subtype": audio.subtype,
            "decoded_native_float32_le_interleaved_sha256": hashlib.sha256(
                np.ascontiguousarray(samples, dtype="<f4").tobytes()
            ).hexdigest(),
        }


def _length_summary(values: list[int]) -> dict:
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p50": ordered[math.ceil(len(values) * 0.50) - 1] if values else None,
        "p95": ordered[math.ceil(len(values) * 0.95) - 1] if values else None,
        "p99": ordered[math.ceil(len(values) * 0.99) - 1] if values else None,
        "max": ordered[-1] if values else None,
        "over_48": sum(value > RUNNER_MAX_TOKENS for value in values),
        "over_48_including_one_turn_terminator": sum(value + 1 > RUNNER_MAX_TOKENS for value in values),
        "histogram": dict(sorted(Counter(values).items())),
    }


def prepare(args: argparse.Namespace) -> None:
    import jieba
    import simalign.simalign as simalign_impl
    import soundfile
    import torch
    from transformers import AutoTokenizer

    source = args.input.resolve(strict=True)
    labse = args.labse_model.resolve(strict=True)
    qwen = args.qwen_tokenizer.resolve(strict=True)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = [TRAIN_FILE, ALIGNMENT_FILE, STATS_FILE, PROVENANCE_FILE]
    for name in files:
        if (out / name).exists() or (out / f"{name}.partial").exists():
            raise FileExistsError(f"refusing to overwrite existing output or evidence: {out / name}")

    source_bytes = source.read_bytes()
    source_lines = source_bytes.splitlines()
    if len(source_lines) != args.expected_records:
        raise ValueError(f"expected {args.expected_records} lines, found {len(source_lines)}")
    input_sha = hashlib.sha256(source_bytes).hexdigest()
    code_path = Path(__file__).resolve()
    code_sha = _file_sha256(code_path)
    labse_hashes = _file_hashes(labse, (
        "model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.txt", "special_tokens_map.json",
    ))
    qwen_hashes = _file_hashes(qwen, (
        "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
        "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
    ))
    if not {"model.safetensors", "tokenizer.json", "config.json"} <= labse_hashes.keys():
        raise ValueError("expected local LaBSE safetensors, fast tokenizer and config")
    if not {"tokenizer.json", "tokenizer_config.json"} <= qwen_hashes.keys():
        raise ValueError("expected local Qwen fast tokenizer and config")

    torch.set_num_threads(args.torch_threads)
    aligner = simalign_impl.SentenceAligner(
        model=str(labse), token_type="bpe", distortion=DISTORTION,
        matching_methods="i", device="cpu", layer=ALIGNER_LAYER,
    )
    align_tokenizer = aligner.embed_loader.tokenizer
    if not align_tokenizer.is_fast:
        raise ValueError("expected LaBSE fast tokenizer for SimAlign pretokenized inputs")
    qwen_tokenizer = AutoTokenizer.from_pretrained(qwen, local_files_only=True, use_fast=True)
    segmenter = jieba.Tokenizer()
    segmenter.initialize()
    all_counts: list[int] = []
    counts_by_stage: dict[str, list[int]] = {"nonfinal": [], "final": []}
    exceptional_turns = []
    counts: Counter = Counter()
    seen = set()

    with (out / f"{TRAIN_FILE}.partial").open("x", encoding="utf-8") as train, (
        out / f"{ALIGNMENT_FILE}.partial"
    ).open("x", encoding="utf-8") as evidence:
        train.flush()
        for line_number, raw in enumerate(source_lines, 1):
            row_id = None
            try:
                row = json.loads(raw)
                row_id = row["id"]
                if not isinstance(row_id, str) or not row_id or row_id in seen:
                    raise ValueError(f"invalid or duplicate input ID: {row_id!r}")
                if {"turns", "alignment_provenance"} & row.keys():
                    raise ValueError("input already has output fields")
                audio = _audio_evidence(row, soundfile)
                total = audio["segment_samples_16khz"]
                source_map = map_source_word_times(row["source_text"], row["words"], total)
                target_text = row["target_text"]
                spans = _target_spans(target_text, segmenter)
                src_tokens = [word["text"] for word in source_map]
                tgt_tokens = [target_text[start:end] for start, end in spans]
                for tokens in (src_tokens, tgt_tokens):
                    pieces = [align_tokenizer.tokenize(token) for token in tokens]
                    if not pieces or any(not word for word in pieces):
                        raise ValueError("alignment tokenizer produced an empty unit")
                    if sum(map(len, pieces)) + align_tokenizer.num_special_tokens_to_add() > align_tokenizer.model_max_length:
                        raise ValueError("alignment would truncate LaBSE input")
                    expected_tokens = [token for word in pieces for token in word]
                    actual_ids = align_tokenizer(tokens, is_split_into_words=True, add_special_tokens=False)["input_ids"]
                    if align_tokenizer.convert_tokens_to_ids(expected_tokens) != actual_ids:
                        raise ValueError("SimAlign subword indices disagree with LaBSE model input")
                pairs = aligner.get_word_aligns(src_tokens, tgt_tokens)["itermax"]
                turns, mapping = build_turns(target_text, spans, [item["end_sample"] for item in source_map], pairs, total)
                tokens_per_turn = [len(ids) for ids in qwen_tokenizer(
                    [turn["target_text"] for turn in turns], add_special_tokens=False,
                )["input_ids"]]
                original_row_hash = hashlib.sha256(raw).hexdigest()
                _dump(evidence, {
                    "id": row_id,
                    "input_line": line_number,
                    "input_line_sha256": original_row_hash,
                    "source_text": row["source_text"],
                    "target_text": target_text,
                    "audio": audio,
                    "manifest_words_relative_sec": row["words"],
                    "source_tokens": source_map,
                    "target_tokens": mapping,
                    "alignment_pairs_source_target": pairs,
                    "turn_end_samples": [turn["end_sample"] for turn in turns],
                    "turn_target_token_counts": tokens_per_turn,
                })
                _dump(train, {
                    **row,
                    "turns": turns,
                    "alignment_provenance": {
                        "method": METHOD,
                        "input_line": line_number,
                        "input_line_sha256": original_row_hash,
                        "alignment_file": ALIGNMENT_FILE,
                        "alignment_line": line_number,
                        "run_provenance": PROVENANCE_FILE,
                    },
                })
            except Exception as error:
                raise RuntimeError(f"input line {line_number}, id={row_id!r}") from error
            seen.add(row_id)
            counts["records"] += 1
            counts["turns"] += len(turns)
            counts["empty_turns"] += sum(not turn["target_text"] for turn in turns)
            counts["short_final_turns"] += bool(total % TURN_SAMPLES)
            counts["records_with_nonfinal_text"] += any(turn["target_text"] for turn in turns[:-1])
            counts["multi_turn_records"] += len(turns) > 1
            counts["timed_source_tokens"] += sum(bool(item["timed_word_indices"]) for item in source_map)
            counts["unmapped_source_tokens"] += sum(not item["timed_word_indices"] for item in source_map)
            counts["unaligned_target_tokens"] += sum(not item["direct_source_indices"] for item in mapping)
            counts["target_tokens"] += len(mapping)
            for turn, length in zip(turns, tokens_per_turn):
                all_counts.append(length)
                counts_by_stage["final" if turn["is_final_turn"] else "nonfinal"].append(length)
                if length + 1 > RUNNER_MAX_TOKENS:
                    exceptional_turns.append({"id": row_id, "input_line": line_number, **turn, "tokens": length})
            if line_number == 1 or line_number % 128 == 0:
                evidence.flush()
                train.flush()
                print(f"prepared {line_number}/{args.expected_records}", flush=True)

    with (out / f"{STATS_FILE}.partial").open("x", encoding="utf-8") as stream:
        json.dump({
            "tokenizer_path": str(qwen),
            "add_special_tokens": False,
            "runner_max_new_tokens": RUNNER_MAX_TOKENS,
            "truncation_applied": False,
            "coverage": dict(counts),
            "all": _length_summary(all_counts),
            "nonempty": _length_summary([length for length in all_counts if length]),
            **{kind: _length_summary(lengths) for kind, lengths in counts_by_stage.items()},
            "turns_over_cap_with_terminator": exceptional_turns,
        }, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")

    provenance = {
        "complete": True,
        "training_gate": "not_run",
        "input": {"path": str(source), "sha256": input_sha, "records": len(seen)},
        "code": {"path": str(code_path), "sha256": code_sha},
        "labse": {"path": str(labse), "sha256_by_file": labse_hashes},
        "qwen_tokenizer": {"path": str(qwen), "sha256_by_file": qwen_hashes},
        "alignment": {
            "method": METHOD, "layer": ALIGNER_LAYER, "distortion": DISTORTION, "token_type": "bpe",
            "target_segmentation": "jieba_default_hmm_preserve_original_character_spans",
            "nonfinal_policy": "latest_direct_source_word_end_then_target_prefix_cumulative_max",
            "unaligned_target_policy": "final_only",
            "unmapped_source_policy": "final_only",
            "old_alignments_reused": False,
            "sample_rate": SAMPLE_RATE,
            "turn_samples": TURN_SAMPLES,
            "word_end_quantization": "ceil_decimal_seconds_times_16000",
        },
        "runtime": {
            "python": sys.version,
            "device": "cpu",
            "image_id": os.environ.get("SFT_TARGETS_IMAGE_ID"),
            "torch_threads": torch.get_num_threads(),
            "versions": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "tokenizers", "simalign", "jieba", "soundfile", "numpy", "scikit-learn",
            )},
            "simalign_code_sha256": _file_sha256(Path(simalign_impl.__file__)),
            "jieba_dictionary_sha256": _file_sha256(Path(jieba.__file__).with_name(jieba.DEFAULT_DICT_NAME)),
            "command": sys.argv,
        },
        "outputs_sha256": {name: _file_sha256(out / f"{name}.partial") for name in files[:-1]},
    }
    if _file_sha256(source) != input_sha or _file_sha256(code_path) != code_sha:
        raise RuntimeError("input manifest or preparation code changed during build")
    with (out / f"{PROVENANCE_FILE}.partial").open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    for name in files:
        (out / f"{name}.partial").rename(out / name)
    print(f"complete: {len(seen)} records, {counts['turns']} turns, {out / TRAIN_FILE}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--labse-model", type=Path, default=Path.home() / "models/LaBSE")
    parser.add_argument("--qwen-tokenizer", type=Path, default=Path.home() / "models/Qwen3-8B")
    parser.add_argument("--expected-records", type=int, default=4096)
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args()
    if args.expected_records < 1 or args.torch_threads < 1:
        parser.error("--expected-records and --torch-threads must be positive")
    prepare(args)


if __name__ == "__main__":
    main()

"""Offline 960 ms En→Zh SFT v2 evaluation. No decoder or confirmation-set reader.

Inputs to `review`/`lock` are JSON objects with `evaluation_sha256` (the file
hash) and `rows`. Each row joins to a Stage A utterance by `split`, `arm`, `id`
and `evidence_sha256` (copied from the evaluation). Order is immaterial.

Human rows cover base and every automatic pass. Each contains `reviewer`,
`rationale`, `history_protocol: "actual_committed_prefix"`, `source_verified`,
`true_repeat`, `material_omission`, `final_turn_omission`, `critical_error`,
`key_recovery_turn` (zero-based or null), and `immediate_eos_reviews` (each
with `turn_idx` and `decision`: `should_wait`, `should_write`, or `uncertain`).
Use the ordered `accepted_text` values before a turn as its committed history.
An existing critical error may be matched by the same source-anchored
`critical_error_source_key` in both arms; otherwise a candidate flag is new.

XCOMET rows cover base and every candidate that passes the human screen, with
one `score` per row. The enclosing object also requires `model` (Unbabel/XCOMET-XL),
`aggregation` (utterance_arithmetic_mean), `protocol_version`, and `weights`
(`path`, `sha256`). The evaluator checks coverage and provenance of external
attestations and scores; it performs neither the review nor XCOMET inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

import sacrebleu
import soundfile
from sacrebleu.metrics import BLEU, CHRF

OMNI_ROOT = Path(__file__).resolve().parents[1] / "third_party/OmniSTEval"
sys.path.insert(0, str(OMNI_ROOT))
import omnisteval
from omnisteval import data as omni_data, scoring as omni_scoring


PILOT_R1 = Path(__file__).resolve().parents[1] / "runs/en_zh_960ms_pilot_20261211_r1"
FROZEN_SHA256 = {
    "sanity15": "1fff0bcfddf3f24b97d3e0081da32555d9c5e1b1e8847454685ac4edc485e875",
    "holdout20": "c3602db7488b348065cca9ea0433400346ed025b84d800a3c6450b17defe9e6d",
}
R1_BASE_LEDGER_SHA256 = {
    "sanity15": "243db3f1e3e8163085961f6d45b008b22a747064433bb9039a591ff878926bb1",
    "holdout20": "00331f3b1254333ff1e22e8ef0f3e0d2e1e572bc485bc1b7432afaa71824d7eb",
}
SPLIT_SIZES = {"sanity15": 15, "holdout20": 20}
STEPS = (64, 128, 250, 500, 1000)
BASE = "base_v2"
CANDIDATES = {f"step_{step}": step for step in STEPS}
ARMS = (BASE, *CANDIDATES)
CHECKPOINT_FILES = ("lora/adapter_config.json", "lora/adapter_model.safetensors", "speech_adapter.safetensors")
RUN_CONFIG = {
    "policy": "no_retain", "tgt_lang": "zh", "streaming_prompt_mode": "standard",
    "chunk_ms": 960, "max_new_tokens": 48, "external_tail_truncation_enabled": False,
    "explicit_end_of_speech": True, "whisper_left_context_ms": 15000,
    "whisper_do_normalize": True, "whisper_padding_mask": False,
}
CHECKPOINT_PROTOCOL = {key: RUN_CONFIG[key] for key in (
    "streaming_prompt_mode", "whisper_left_context_ms", "whisper_do_normalize",
    "whisper_padding_mask", "explicit_end_of_speech")}
THRESHOLDS = {"length_ratio": [0.80, 1.30], "candidate_empty_max": 0,
              "latency_relative_increase_max": 0.05, "quality_min_delta": 0,
              "true_repeat_max_per_split": 1, "key_recoveries_min_total": 1,
              "material_omission_increase_max": 0, "new_critical_errors_max": 0,
              "final_only_recoveries_max": 0, "xcomet_min_delta": 0}
LATENCY = ("CA_LAAL_ms", "CA_sample_mean_emit_ms")
RATE = 16000
CHUNK_SAMPLES = 15360


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _provenance(path: Path) -> dict:
    path = _offline_path(path)
    return {"path": str(path), "sha256": _sha256(path)}


def _offline_path(path: Path) -> Path:
    resolved = path.resolve(strict=True)
    if any("confirm50" in part.lower() for value in (path, resolved) for part in value.parts):
        raise ValueError("This offline utility does not read Confirm50 inputs")
    return resolved


def _snapshot(path: Path, *, lines: bool = False) -> tuple[dict | list[dict], dict]:
    path = _offline_path(path)
    content = path.read_bytes()
    provenance = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}
    if lines:
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"{path}: expected JSONL objects")
        return rows, provenance
    obj = json.loads(content)
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return obj, provenance


def _exact(actual: dict, expected: dict, where: str) -> None:
    for field, value in expected.items():
        observed = actual.get(field)
        if field not in actual or type(observed) is not type(value) or observed != value:
            raise ValueError(f"{where}: invalid {field}: expected {value!r}, got {observed!r}")


def _number(value: object, where: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number")
    return float(value)


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected nonempty text")
    return value


def _near(value: object, expected: float, where: str, tol: float = 1e-6) -> float:
    observed = _number(value, where)
    if abs(observed - expected) > tol:
        raise ValueError(f"{where}: expected {expected} within {tol}, got {observed}")
    return observed


def _nonspace(text: str) -> str:
    return "".join(char for char in text if not char.isspace())


def _evidence_hash(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _manifest(path: Path, split: str, wav_info: dict) -> tuple[list[dict], dict]:
    records, provenance = _snapshot(path, lines=True)
    if provenance["sha256"] != FROZEN_SHA256[split]:
        raise ValueError(f"{path}: does not match frozen r1 {split} SHA-256")
    if len(records) != SPLIT_SIZES[split]:
        raise ValueError(f"{path}: incomplete or extra manifest rows")
    seen = set()
    for record in records:
        uid = _text(record.get("id"), str(path))
        if uid in seen:
            raise ValueError(f"{path}: duplicate manifest ID {uid}")
        seen.add(uid)
        wav = _text(record.get("wav_path"), uid)
        _text(record.get("source_text"), uid)
        _text(record.get("target_text"), uid)
        offset = _number(record.get("offset_sec"), uid)
        duration = _number(record.get("duration_sec"), uid)
        start, length = round(offset * RATE), round(duration * RATE)
        if wav not in wav_info:
            wav_info[wav] = soundfile.info(_offline_path(Path(wav)))
        info = wav_info[wav]
        if (offset < 0 or length <= 0 or start + length > info.frames
                or info.samplerate != RATE or info.channels != 1):
            raise ValueError(f"{uid}: invalid original 16 kHz mono audio extent")
        record["start_sample"] = start
        record["end_sample"] = start + length
        record["turn_end_samples"] = [*range(CHUNK_SAMPLES, length, CHUNK_SAMPLES), length]
    return records, provenance


def _utterance(record: dict, instance: dict, turns: list[dict], arm_dir: Path) -> dict:
    uid = record["id"]
    where = f"{arm_dir}/{uid}"
    _exact(instance, {"index": uid}, where)
    ends = record["turn_end_samples"]
    _near(instance.get("source_length"), ends[-1] / 16, f"{where}: source_length")
    elapsed = instance.get("elapsed")
    if not isinstance(elapsed, list):
        raise ValueError(f"{where}: missing elapsed stream")
    text_parts, units, delays, evidence = [], [], [], []
    start = char_cursor = 0
    ca_finish = ca_uncertainty = 0.0
    for index, (end, turn) in enumerate(zip(ends, turns)):
        ctx = f"{where} turn {index}"
        final = index == len(ends) - 1
        frames = max(1, round((end - start) / 320))
        reason = turn.get("stop_reason")
        cap = RUN_CONFIG["max_new_tokens"]
        count = turn.get("raw_draft_tokens")
        if type(count) is not int or not 0 <= count <= cap:
            raise ValueError(f"{ctx}: invalid raw_draft_tokens")
        natural = reason == "eos"
        if ((natural and count == cap)
                or (not natural and (reason != ("end_of_stream" if final else "max_tokens") or count != cap))):
            raise ValueError(f"{ctx}: invalid stop_reason/token cap combination")
        text = turn.get("accepted_text")
        if not isinstance(text, str) or (count == 0 and text):
            raise ValueError(f"{ctx}: invalid accepted_text")
        _exact(turn, {
            "utt_id": uid, "turn_idx": index, "policy": "no_retain", "is_final_turn": final,
            "end_of_speech_prompt": final,
            "num_audio_frames_in_turn": frames, "committed_audio_frames": frames,
            "actual_resubmitted_old_frames": 0, "planned_retain_frames": 0,
            "external_rule_truncated": False, "model_emitted_eos": natural,
            "immediate_eos_wait": natural and count == 0, "accepted_tokens": count,
            "char_start": char_cursor, "char_end": char_cursor + len(text),
        }, ctx)
        end_ms = end / 16
        _near(turn.get("chunk_start_ms"), start / 16, f"{ctx}: chunk_start_ms")
        _near(turn.get("chunk_end_ms"), end_ms, f"{ctx}: chunk_end_ms")
        compute = _number(turn.get("turn_compute_ms"), f"{ctx}: turn_compute_ms")
        if compute < 0:
            raise ValueError(f"{ctx}: negative turn_compute_ms")
        ca_uncertainty = (0 if end_ms >= ca_finish + ca_uncertainty else ca_uncertainty) + 0.00501
        estimated = max(ca_finish, end_ms) + compute
        new_units = list(_nonspace(text))
        start_unit, end_unit = len(units), len(units) + len(new_units)
        ca_values = elapsed[start_unit:end_unit]
        if len(ca_values) != len(new_units):
            raise ValueError(f"{ctx}: incomplete elapsed stream")
        if ca_values:
            observed = _near(ca_values[0], estimated, f"{ctx}: elapsed", ca_uncertainty)
            if observed < max(end_ms, ca_finish - (ca_uncertainty - 0.00501)) - 1e-6:
                raise ValueError(f"{ctx}: noncausal elapsed")
            for value in ca_values[1:]:
                _near(value, observed, f"{ctx}: elapsed within turn")
            ca_finish, ca_uncertainty = observed, 0.0
        else:
            ca_finish = estimated
        evidence.append({**turn, "source_end_sample": record["start_sample"] + end,
                         "ca_finish_ms": ca_finish, "ca_finish_observed": bool(ca_values),
                         "new_nonspace_chars": len(new_units), "elapsed": ca_values})
        text_parts.append(text)
        units.extend(new_units)
        delays.extend([end_ms] * len(new_units))
        start, char_cursor = end, char_cursor + len(text)

    hypothesis = "".join(text_parts).strip()
    _exact(instance, {"prediction": hypothesis, "units": units}, where)
    if not isinstance(instance.get("delays"), list) or len(instance["delays"]) != len(units) or len(elapsed) != len(units):
        raise ValueError(f"{where}: delay and emission-unit lengths differ")
    for actual, expected in zip(instance["delays"], delays):
        _near(actual, expected, f"{where}: delays")
    if any(curr < prev for prev, curr in zip(elapsed, elapsed[1:])):
        raise ValueError(f"{where}: elapsed stream is not monotonic")

    reference = record["target_text"]
    laal = None
    if units:
        metric_input = omni_data.Instance(prediction=hypothesis, reference=_nonspace(reference),
                                          latency_unit="char", source_length=ends[-1] / 16,
                                          emission_ca=elapsed)
        laal = _number(omni_scoring.LAALScorer(computation_aware=True).compute(metric_input),
                       f"{where}: CA-LAAL")
    result = {
        "id": uid, "audio": {field: record[field] for field in ("wav_path", "start_sample", "end_sample")},
        "source": record["source_text"], "reference": reference, "prediction": hypothesis,
        "prediction_nonspace_chars": len(units), "source_length_ms": ends[-1] / 16,
        "body_tokens": sum(turn["accepted_tokens"] for turn in evidence),
        "final_new_text": text_parts[-1], "final_new_nonspace_chars": evidence[-1]["new_nonspace_chars"],
        "CA_LAAL_ms": laal, "CA_sample_mean_emit_ms": mean(elapsed) if elapsed else None,
        "turns": evidence,
    }
    result["evidence_sha256"] = _evidence_hash(result)
    return result


def _metrics(rows: list[dict]) -> dict:
    hyps = [row["prediction"] for row in rows]
    refs = [row["reference"] for row in rows]
    bleu, chrf = BLEU(tokenize="zh"), CHRF()
    quality = {
        "BLEU": _number(bleu.corpus_score(hyps, [refs]).score, "BLEU"),
        "chrF": _number(chrf.corpus_score(hyps, [refs]).score, "chrF"),
    }
    emitted = [row for row in rows if row["prediction_nonspace_chars"]]
    turns = [turn for row in rows for turn in row["turns"]]
    caps = [turn for turn in turns if not turn["model_emitted_eos"]]
    immediate = [turn for turn in turns if turn["immediate_eos_wait"]]
    nonfinal_turns = len(turns) - len(rows)
    nonfinal_waits = sum(not turn["is_final_turn"] for turn in immediate)
    return {**quality, **{key: mean(row[key] for row in emitted) if emitted else None for key in LATENCY},
            "metric_signatures": {"BLEU": str(bleu.get_signature()), "chrF": str(chrf.get_signature())},
            "utterances": len(rows), "latency_utterances": len(emitted),
            "empty_utterances": len(rows) - len(emitted),
            "empty_ids": [row["id"] for row in rows if not row["prediction_nonspace_chars"]],
            "nonspace_length_ratio": sum(row["prediction_nonspace_chars"] for row in rows)
            / sum(len(_nonspace(ref)) for ref in refs),
            "turns": len(turns), "natural_eos_turns": len(turns) - len(caps),
            "max_cap_turns": len(caps), "final_max_cap_turns": sum(turn["is_final_turn"] for turn in caps),
            "immediate_empty_eos_turns": len(immediate),
            "nonfinal_immediate_empty_eos_turns": nonfinal_waits,
            "nonfinal_immediate_empty_eos_rate": nonfinal_waits / nonfinal_turns if nonfinal_turns else None,
            "nonfinal_turns": nonfinal_turns}


def r1_wait_reference(split: str) -> dict:
    """Descriptive only: r1 lacks the v2 prompt and 15 s context."""
    path = PILOT_R1 / "npu_run" / f"{split}_base" / "turn_audit.jsonl"
    turns, provenance = _snapshot(path, lines=True)
    if provenance["sha256"] != R1_BASE_LEDGER_SHA256[split]:
        raise ValueError(f"{path}: does not match frozen r1 base ledger SHA-256")
    nonfinal = [turn for turn in turns if turn["is_final_turn"] is False]
    waits = sum(turn["immediate_eos_wait"] is True for turn in nonfinal)
    return {"descriptive_only": True, "ledger": provenance, "nonfinal_turns": len(nonfinal),
            "nonfinal_immediate_empty_eos_turns": waits,
            "nonfinal_immediate_empty_eos_rate": waits / len(nonfinal)}


def _read_arm(directory: Path, records: list[dict], arm: str) -> dict:
    summary, summary_input = _snapshot(directory / "run_summary.json")
    instances, instance_input = _snapshot(directory / "instances.omnisteval.jsonl", lines=True)
    turns, turn_input = _snapshot(directory / "turn_audit.jsonl", lines=True)
    total_turns = sum(len(row["turn_end_samples"]) for row in records)
    _exact(summary, {**RUN_CONFIG, "multiturn_adapter_dir": None, "shard_idx": 0, "num_shards": 1,
                     "num_utterances": len(records), "num_total_turns": total_turns,
                     "num_non_final_turns": total_turns - len(records),
                     "total_actual_resubmitted_old_frames": 0, "final_turn_received_old_frames": 0},
           str(directory))
    if arm == BASE:
        _exact(summary, {"joint_sft_checkpoint": None}, str(directory))
        checkpoint_path = None
    else:
        checkpoint = Path(_text(summary.get("joint_sft_checkpoint"), f"{directory}: joint_sft_checkpoint"))
        if not checkpoint.is_absolute():
            raise ValueError(f"{directory}: joint_sft_checkpoint must be an absolute path")
        checkpoint_path = str(_offline_path(checkpoint))
    if [row.get("index") for row in instances] != [row["id"] for row in records]:
        raise ValueError(f"{directory}: prediction coverage/order mismatch")
    if len(turns) != total_turns:
        raise ValueError(f"{directory}: incomplete or extra turn ledger")
    rows, cursor = [], 0
    for record, instance in zip(records, instances):
        next_cursor = cursor + len(record["turn_end_samples"])
        rows.append(_utterance(record, instance, turns[cursor:next_cursor], directory))
        cursor = next_cursor
    return {"config": {**RUN_CONFIG, "multiturn_adapter_dir": None, "joint_sft_checkpoint": checkpoint_path},
            "metrics": _metrics(rows),
            "inputs": {"summary": summary_input, "predictions": instance_input, "turns": turn_input},
            "per_utterance": rows}


def _paired(base: dict, candidate: dict) -> dict:
    low, high = THRESHOLDS["length_ratio"]
    matched = (candidate["empty_ids"] == base["empty_ids"] and candidate["latency_utterances"] > 0)
    checks = {
        "full_coverage": True,
        "zero_candidate_empty": candidate["empty_utterances"] <= THRESHOLDS["candidate_empty_max"],
        "nonspace_length_ratio": low <= candidate["nonspace_length_ratio"] <= high,
        "BLEU_not_lower": candidate["BLEU"] - base["BLEU"] >= THRESHOLDS["quality_min_delta"],
        "chrF_not_lower": candidate["chrF"] - base["chrF"] >= THRESHOLDS["quality_min_delta"],
        "matched_latency_denominator": matched,
    }
    for metric in LATENCY:
        checks[f"{metric}_within_limit"] = bool(
            matched and candidate[metric] <= base[metric]
            + abs(base[metric]) * THRESHOLDS["latency_relative_increase_max"])
    return {"automatic_pass": all(checks.values()), "checks": checks,
            "deltas": {metric: candidate[metric] - base[metric] if metric not in LATENCY or matched else None
                       for metric in ("BLEU", "chrF", *LATENCY)}}


def _scoring() -> dict:
    if any(not Path(module.__file__).resolve().is_relative_to(OMNI_ROOT)
           for module in (omnisteval, omni_data, omni_scoring)):
        raise ValueError("Expected the repository's vendored OmniSTEval scorer")
    return {"evaluator": _provenance(Path(__file__)), "sacrebleu": sacrebleu.__version__,
            "omni_version": omnisteval.__version__,
            "omni_sources": [_provenance(Path(module.__file__)) for module in (omni_scoring, omni_data)],
            "CA_LAAL_ms": "OmniSTEval LAALScorer(computation_aware=True), nonspace char, utterance mean",
            "CA_sample_mean_emit_ms": "utterance mean of nonspace-char CA emission means",
            "empty_latency": "excluded; compare only identical nonempty utterance IDs"}


def _checkpoint(directory: Path, step: int) -> dict:
    metadata, source = _snapshot(directory / "checkpoint.json")
    _exact(metadata, {"format": "joint_sft_v2", "optimizer_step": step, "weights_only": True}, str(directory))
    protocol = metadata.get("protocol")
    if not isinstance(protocol, dict) or set(protocol) != set(CHECKPOINT_PROTOCOL):
        raise ValueError(f"{directory}: invalid checkpoint protocol")
    _exact(protocol, CHECKPOINT_PROTOCOL, str(directory))
    declared = metadata.get("files_sha256")
    if (not isinstance(declared, dict) or set(declared) != set(CHECKPOINT_FILES)
            or not _is_sha256(metadata.get("train_manifest_sha256"))):
        raise ValueError(f"{directory}: incomplete checkpoint SHA-256 metadata")
    files = {name: _provenance(directory / name) for name in CHECKPOINT_FILES}
    for name, provenance in files.items():
        path = Path(provenance["path"])
        if not path.is_relative_to(directory) or path.stat().st_size == 0 or provenance["sha256"] != declared[name]:
            raise ValueError(f"{directory}: invalid checkpoint file or SHA-256: {name}")
    return {"path": str(directory), "checkpoint_json": source, "files": files, "metadata": metadata}


def evaluate(run_root: Path, sanity_manifest: Path, holdout_manifest: Path) -> dict:
    """Audit every frozen split and arm; automatic passes are not selection decisions."""
    run_root = _offline_path(run_root)
    splits, paths, seen_ids, manifests, wav_info = {}, set(), set(), {}, {}
    for split, path in zip(SPLIT_SIZES, (sanity_manifest, holdout_manifest)):
        records, provenance = _manifest(path, split, wav_info)
        ids = {row["id"] for row in records}
        if seen_ids & ids:
            raise ValueError("Frozen split IDs overlap")
        seen_ids |= ids
        manifests[split] = provenance
        arms = {}
        for arm in ARMS:
            result = _read_arm(run_root / f"{split}_{arm}", records, arm)
            sources = {item["path"] for item in result["inputs"].values()}
            if sources & paths:
                raise ValueError("Reused decode artifact path across arms/splits")
            paths |= sources
            arms[arm] = result
        splits[split] = {"r1_base_wait_reference": r1_wait_reference(split), "arms": arms, "paired": {
            arm: _paired(arms[BASE]["metrics"], arms[arm]["metrics"]) for arm in CANDIDATES}}
    checkpoints = {}
    for arm, step in CANDIDATES.items():
        directories = {entry["arms"][arm]["config"]["joint_sft_checkpoint"] for entry in splits.values()}
        expected = run_root / "train" / arm
        if directories != {str(expected)}:
            raise ValueError(f"{arm}: both splits must use {expected}")
        checkpoints[arm] = _checkpoint(expected, step)
    manifest_hashes = {item["metadata"]["train_manifest_sha256"] for item in checkpoints.values()}
    if len(manifest_hashes) != 1:
        raise ValueError("Checkpoints do not share a frozen training manifest SHA-256")
    return {"schema": "sft-v2-evaluation-v1", "run_root": str(run_root), "manifests": manifests,
            "thresholds": THRESHOLDS, "scoring": _scoring(), "splits": splits,
            "checkpoints": checkpoints, "candidates": {
                arm: {"training_step": step, "automatic_pass": all(
                    entry["paired"][arm]["automatic_pass"] for entry in splits.values())}
                for arm, step in CANDIDATES.items()},
            "human_review": {"status": "pending", "same_history_verified": False},
            "xcomet": {"status": "pending"}, "selection_ready": False, "confirm50_opened": False}


def _validated_evaluation(path: Path) -> tuple[dict, dict]:
    saved, source = _snapshot(path)
    _exact(saved, {"schema": "sft-v2-evaluation-v1"}, str(path))
    manifests = saved["manifests"]
    current = evaluate(Path(saved["run_root"]), Path(manifests["sanity15"]["path"]),
                       Path(manifests["holdout20"]["path"]))
    if saved != current:
        raise ValueError("Evaluation or its inputs changed; recorded provenance no longer matches")
    return current, source


def _review_rows(path: Path, evaluation_sha: str, report: dict, arms: tuple[str, ...]) -> tuple[dict, dict, dict]:
    obj, source = _snapshot(path)
    _exact(obj, {"evaluation_sha256": evaluation_sha}, str(path))
    expected = {(split, arm, row["id"]): row for split in SPLIT_SIZES for arm in arms
                for row in report["splits"][split]["arms"][arm]["per_utterance"]}
    rows = obj.get("rows")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError(f"{path}: incomplete or extra review rows (expected {len(expected)})")
    checked = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: invalid review row")
        key = tuple(_text(row.get(field), str(path)) for field in ("split", "arm", "id"))
        if key not in expected or key in checked:
            raise ValueError(f"{path}: unexpected or duplicate review row {key}")
        evidence = expected[key]
        _exact(row, {"evidence_sha256": evidence["evidence_sha256"]}, f"{path} {key}")
        checked[key] = (row, evidence)
    return checked, obj, source


def _read_human(path: Path, evaluation_sha: str, report: dict, arms: tuple[str, ...]) -> dict:
    rows, _, provenance = _review_rows(path, evaluation_sha, report, arms)
    for key, (row, evidence) in rows.items():
        where = f"{path} {key}"
        _exact(row, {"history_protocol": "actual_committed_prefix", "source_verified": True}, where)
        for label in ("reviewer", "rationale"):
            _text(row.get(label), f"{where} {label}")
        for field in ("true_repeat", "material_omission", "critical_error", "final_turn_omission"):
            if type(row.get(field)) is not bool:
                raise ValueError(f"{where}: {field} must be a reviewed boolean")
        turn = row.get("key_recovery_turn")
        if ("key_recovery_turn" not in row or (turn is not None and
                (key[1] == BASE or type(turn) is not int or not 0 <= turn < len(evidence["turns"])
                 or not evidence["turns"][turn]["new_nonspace_chars"]))):
            raise ValueError(f"{where}: invalid key_recovery_turn")
        expected_waits = {turn["turn_idx"] for turn in evidence["turns"] if turn["immediate_eos_wait"]}
        immediate = row.get("immediate_eos_reviews")
        if not isinstance(immediate, list) or len(immediate) != len(expected_waits):
            raise ValueError(f"{where}: incomplete immediate-EOS review")
        for verdict in immediate:
            if (not isinstance(verdict, dict) or type(verdict.get("turn_idx")) is not int
                    or verdict["turn_idx"] not in expected_waits
                    or verdict.get("decision") not in ("should_wait", "should_write", "uncertain")):
                raise ValueError(f"{where}: invalid/duplicate same-history immediate-EOS verdict")
            expected_waits.remove(verdict["turn_idx"])

    def summarize(split: str, arm: str) -> dict:
        section = [pair for (row_split, row_arm, _), pair in rows.items() if (row_split, row_arm) == (split, arm)]
        labels = {field: [row["id"] for row, _ in section if row[field]]
                  for field in ("true_repeat", "material_omission", "final_turn_omission", "critical_error")}
        recoveries, final_only, new_critical = [], [], []
        waits = {"should_wait": 0, "should_write": 0, "uncertain": 0}
        for row, evidence in section:
            for item in row["immediate_eos_reviews"]:
                waits[item["decision"]] += 1
            if arm == BASE:
                continue
            base = rows[(split, BASE, row["id"])][0]
            if row["critical_error"]:
                key = row.get("critical_error_source_key")
                if not base["critical_error"] or not isinstance(key, str) or not key.strip() or key != base.get("critical_error_source_key"):
                    new_critical.append(row["id"])
            turn = row["key_recovery_turn"]
            if turn is not None:
                if not base["material_omission"]:
                    raise ValueError(f"{path}: {split} {arm} {row['id']}: recovery lacks a base omission")
                recoveries.append(row["id"])
                if evidence["turns"][turn]["is_final_turn"]:
                    final_only.append(row["id"])
        return {"coverage": len(section), "utterance_ids_by_label": labels, "immediate_eos_verdicts": waits,
                "key_recoveries": recoveries, "final_only_recoveries": final_only, "new_critical_errors": new_critical}

    results = {}
    for arm in arms:
        sections = {split: summarize(split, arm) for split in SPLIT_SIZES}
        result = {"splits": sections, **{field: sum(len(section[field]) for section in sections.values())
                                       for field in ("key_recoveries", "final_only_recoveries", "new_critical_errors")},
                  "material_omissions": sum(len(section["utterance_ids_by_label"]["material_omission"])
                                            for section in sections.values())}
        if arm != BASE:
            checks = {}
            for split, section in sections.items():
                base = results[BASE]["splits"][split]
                labels, base_labels = section["utterance_ids_by_label"], base["utterance_ids_by_label"]
                checks[split] = {
                    "true_repeats_within_limit": len(labels["true_repeat"]) <= THRESHOLDS["true_repeat_max_per_split"],
                    "omissions_not_increased": len(labels["material_omission"]) - len(base_labels["material_omission"])
                    <= THRESHOLDS["material_omission_increase_max"],
                    "same_history_review_resolved": (section["immediate_eos_verdicts"]["uncertain"] == 0
                                                     and base["immediate_eos_verdicts"]["uncertain"] == 0),
                    "no_new_critical_error": len(section["new_critical_errors"]) <= THRESHOLDS["new_critical_errors_max"],
                }
            result["checks"] = {"splits": checks,
                                "key_recovery_minimum": result["key_recoveries"] >= THRESHOLDS["key_recoveries_min_total"],
                                "no_final_only_recovery": result["final_only_recoveries"] <= THRESHOLDS["final_only_recoveries_max"]}
            result["pass"] = (all(all(gates.values()) for gates in checks.values())
                              and result["checks"]["key_recovery_minimum"] and result["checks"]["no_final_only_recovery"])
        results[arm] = result
    return {"status": "attestations_validated", "history_protocol": "actual_committed_prefix",
            "inputs": provenance, "arms": results}


def _read_xcomet(path: Path, evaluation_sha: str, report: dict, arms: tuple[str, ...]) -> dict:
    rows, card, provenance = _review_rows(path, evaluation_sha, report, arms)
    _exact(card, {"model": "Unbabel/XCOMET-XL", "aggregation": "utterance_arithmetic_mean"}, str(path))
    version = _text(card.get("protocol_version"), f"{path}: protocol_version")
    weights = card.get("weights")
    if not isinstance(weights, dict) or not _is_sha256(weights.get("sha256")):
        raise ValueError(f"{path}: XCOMET weights path and SHA-256 are required")
    weights_path = Path(_text(weights.get("path"), f"{path}: weights path"))
    if not weights_path.is_absolute():
        raise ValueError(f"{path}: XCOMET weights path must be absolute")
    actual = _provenance(weights_path)
    if actual["sha256"] != weights["sha256"] or Path(actual["path"]).stat().st_size == 0:
        raise ValueError(f"{path}: XCOMET weights SHA-256 mismatch or empty weights")
    results = {}
    for arm in arms:
        all_scores, splits = [], {}
        for split in SPLIT_SIZES:
            section = [_number(row.get("score"), f"{path} {key}: score")
                       for key, (row, _) in rows.items() if key[:2] == (split, arm)]
            all_scores.extend(section)
            splits[split] = {"utterances": len(section), "mean": mean(section)}
            if arm != BASE:
                delta = splits[split]["mean"] - results[BASE]["splits"][split]["mean"]
                splits[split].update(delta=delta, passed=delta >= THRESHOLDS["xcomet_min_delta"])
        results[arm] = {"splits": splits, "mean": mean(all_scores), "utterances": len(all_scores)}
        if arm != BASE:
            results[arm]["pass"] = all(section["passed"] for section in splits.values())
    return {"status": "precomputed_scores_validated", "inputs": provenance, "arms": results,
            "protocol": {"model": card["model"], "aggregation": card["aggregation"],
                         "protocol_version": version, "weights": actual}}


def _screen(report: dict, source: dict, human_path: Path, xcomet_path: Path | None) -> dict:
    automatic = tuple(arm for arm in CANDIDATES if report["candidates"][arm]["automatic_pass"])
    human = {"status": "not_applicable_no_automatic_passes"}
    xcomet = {"status": "not_applicable_no_screen_passes"}
    screened, eligible = (), ()
    if automatic:
        human = _read_human(human_path, source["sha256"], report, (BASE, *automatic))
        screened = tuple(arm for arm in automatic if human["arms"][arm]["pass"])
        if screened:
            xcomet = {"status": "pending", "required_arms": [BASE, *screened]}
            if xcomet_path is not None:
                xcomet = _read_xcomet(xcomet_path, source["sha256"], report, (BASE, *screened))
                eligible = tuple(arm for arm in screened if xcomet["arms"][arm]["pass"])
    return {"schema": "sft-v2-review-v1", "evaluation": source, "human_review": human, "xcomet": xcomet,
            "automatic_passes": list(automatic), "human_screen_passes": list(screened),
            "eligible": list(eligible), "confirm50_opened": False}


def select(evaluation: Path, human_review: Path, xcomet: Path) -> dict:
    """Return exactly one frozen winner, or raise without creating a lock."""
    report, source = _validated_evaluation(evaluation)
    reviews = _screen(report, source, human_review, xcomet)
    if not reviews["eligible"]:
        raise ValueError("No eligible checkpoint; no selection lock created")
    ranks = {}
    for arm in reviews["eligible"]:
        rows = [row for split in SPLIT_SIZES for row in report["splits"][split]["arms"][arm]["per_utterance"]]
        pooled = _metrics(rows)
        ranks[arm] = (reviews["human_review"]["arms"][arm]["material_omissions"],
                      -pooled["chrF"], pooled["CA_LAAL_ms"], CANDIDATES[arm])
    winner = min(ranks, key=ranks.__getitem__)
    return {"schema": "sft-v2-selection-lock-v1", "status": "one_checkpoint_locked", "confirm50_opened": False,
            "selected": {"arm": winner, "checkpoint": report["checkpoints"][winner]},
            "rank_order": ["material_omissions_asc", "pooled_chrF_desc", "pooled_CA_LAAL_ms_asc", "training_step_asc"],
            "ranking": [{"arm": arm, "rank_key": ranks[arm]} for arm in sorted(ranks, key=ranks.__getitem__)],
            "evaluation": source, "manifests": report["manifests"], "thresholds": report["thresholds"],
            "base_v2_config": report["splits"]["sanity15"]["arms"][BASE]["config"],
            "scoring": {**report["scoring"], "xcomet": reviews["xcomet"]["protocol"]}, "reviews": reviews}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog="Review and score JSON schemas are documented in the module docstring.")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="audit and score all frozen 15+20 Stage A arms")
    evaluation.add_argument("--run-root", type=Path, required=True)
    evaluation.add_argument("--sanity-manifest", type=Path, default=PILOT_R1 / "sanity15.jsonl")
    evaluation.add_argument("--holdout-manifest", type=Path, default=PILOT_R1 / "holdout20.jsonl")
    evaluation.add_argument("--output", type=Path, required=True)
    for command, help_text in (("review", "audit external human labels and, optionally, precomputed XCOMET"),
                               ("lock", "write one selection lock after all Stage A gates pass")):
        screen = commands.add_parser(command, help=help_text)
        screen.add_argument("--evaluation", type=Path, required=True)
        screen.add_argument("--human-review", type=Path, required=True)
        screen.add_argument("--xcomet", type=Path, required=command == "lock")
        screen.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            result = evaluate(args.run_root, args.sanity_manifest, args.holdout_manifest)
        elif args.command == "review":
            report, source = _validated_evaluation(args.evaluation)
            result = _screen(report, source, args.human_review, args.xcomet)
        else:
            result = select(args.evaluation, args.human_review, args.xcomet)
        rendered = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"sft_v2_eval: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

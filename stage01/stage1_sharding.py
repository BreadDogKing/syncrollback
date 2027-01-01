from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np


def _record_id(record: Dict[str, Any]) -> str:
    return str(record.get("id") or record.get("utt_id") or "")


def partition_records(
    records: Sequence[Dict[str, Any]],
    shard_idx: int,
    num_shards: int,
) -> list[Dict[str, Any]]:
    if num_shards <= 0:
        raise ValueError("num_shards must be a positive integer")
    if shard_idx < 0 or shard_idx >= num_shards:
        raise ValueError("shard_idx must be in [0, num_shards)")
    return list(records[shard_idx::num_shards])


def summarize_stage1_run(
    records: Sequence[Dict[str, Any]],
    audit_rows: Sequence[Dict[str, Any]],
    *,
    policy: str,
    tgt_lang: str,
    chunk_ms: int,
    peak_mem_gb: float,
    streaming_prompt_mode: str = "standard",
    whisper_padding_mask: bool = False,
    whisper_left_context_ms: int = -1,
    whisper_do_normalize: bool = False,
) -> Dict[str, Any]:
    non_final_rows = [row for row in audit_rows if not row.get("is_final_turn", False)]
    per_utt_audits: Dict[str, list[Dict[str, Any]]] = {_record_id(record): [] for record in records}
    for row in audit_rows:
        utt_id = str(row.get("utt_id") or "")
        if utt_id in per_utt_audits:
            per_utt_audits[utt_id].append(row)

    utterance_means = []
    for utt_id in per_utt_audits:
        utterance_rows = per_utt_audits[utt_id]
        non_final_count = sum(1 for row in utterance_rows if not row.get("is_final_turn", False))
        if not non_final_count:
            continue
        utterance_means.append(
            sum(int(row.get("actual_resubmitted_old_frames", 0)) for row in utterance_rows)
            / max(1, non_final_count)
        )

    quantile_values = np.percentile(utterance_means, [0, 25, 50, 75, 100]) if utterance_means else [0.0] * 5
    non_final_denominator = max(1, len(non_final_rows))
    all_turn_denominator = max(1, len(audit_rows))
    total_actual = sum(int(row.get("actual_resubmitted_old_frames", 0)) for row in audit_rows)
    final_turn_received = sum(
        int(row.get("actual_resubmitted_old_frames", 0))
        for row in audit_rows
        if row.get("is_final_turn", False)
    )

    return {
        "policy": policy,
        "tgt_lang": tgt_lang,
        "chunk_ms": chunk_ms,
        "streaming_prompt_mode": streaming_prompt_mode,
        "whisper_padding_mask": whisper_padding_mask,
        "whisper_left_context_ms": whisper_left_context_ms,
        "whisper_do_normalize": whisper_do_normalize,
        "num_utterances": len(records),
        "num_total_turns": len(audit_rows),
        "num_non_final_turns": len(non_final_rows),
        "total_actual_resubmitted_old_frames": total_actual,
        **(dict(initial_stop_overrides=sum(bool(r.get("initial_stop_overridden")) for r in non_final_rows))
           if any(r.get("empty_wait_turns") for r in audit_rows) else {}),
        **(dict(defer_empty=True,
                deferred_empty_turns=sum(bool(r.get("deferred_empty_frames")) for r in non_final_rows),
                deferred_empty_frames=sum(r.get("deferred_empty_frames", 0) for r in non_final_rows))
           if any(r.get("defer_empty") for r in audit_rows) else {}),
        "total_planned_old_frames": sum(int(r.get("R_frames", r.get("planned_retain_frames", 0)))
                                        for r in non_final_rows),
        "final_turn_received_old_frames": final_turn_received,
        "actual_mean_resubmitted_old_frames": total_actual / non_final_denominator if non_final_rows else None,
        "per_utt_mean_resubmitted_quantiles": {
            "min": float(quantile_values[0]),
            "p25": float(quantile_values[1]),
            "p50": float(quantile_values[2]),
            "p75": float(quantile_values[3]),
            "max": float(quantile_values[4]),
        } if utterance_means else None,
        "planned_mean_retain_frames": sum(
            int(row.get("planned_retain_frames", 0)) for row in non_final_rows
        )
        / non_final_denominator,
        "retain_trigger_rate": sum(
            1 for row in non_final_rows if int(row.get("planned_retain_frames", 0)) > 0
        )
        / non_final_denominator,
        **{key + "_count": sum(bool(row.get(key)) for row in non_final_rows)
           for key in ("immediate_eos_wait", "all_draft_truncated", "empty_committed_turn")},
        **{key + "_rate": sum(bool(row.get(key)) for row in non_final_rows)/non_final_denominator
           for key in ("immediate_eos_wait", "all_draft_truncated", "empty_committed_turn")},
        "pre_tail_safe_eos_rate": sum(
            1 for row in non_final_rows if row.get("pre_tail_safe_eos", False)
        )
        / non_final_denominator,
        "external_truncation_rate": sum(
            1 for row in non_final_rows if row.get("external_rule_truncated", False)
        )
        / non_final_denominator,
        "clause_pause_flush_count": sum(
            1 for row in non_final_rows if row.get("clause_pause_flushed", False)
        ),
        "long_pause_unconsumed_count": sum(
            1 for row in non_final_rows if row.get("long_pause_unconsumed_flag", False)
        ),
        "mean_turn_compute_ms": sum(float(row.get("turn_compute_ms", 0.0)) for row in audit_rows)
        / all_turn_denominator,
        "peak_mem_gb": float(peak_mem_gb),
    }


def _read_jsonl(path: Path) -> list[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _prediction_id(row: Dict[str, Any]) -> str:
    return str(row.get("index") or row.get("id") or row.get("utt_id") or "")


def merge_stage1_shards(
    records: Sequence[Dict[str, Any]],
    shard_root: str | Path,
    output_dir: str | Path,
    *,
    num_shards: int,
) -> Dict[str, Any]:
    if num_shards <= 0:
        raise ValueError("num_shards must be a positive integer")
    manifest_ids = [_record_id(record) for record in records]
    if any(not utt_id for utt_id in manifest_ids) or len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("manifest IDs must be non-empty and unique for shard merging")

    root = Path(shard_root)
    merged_predictions: Dict[str, Dict[str, Any]] = {}
    merged_audits: Dict[str, list[Dict[str, Any]]] = {}
    shard_summaries = []
    for shard_idx in range(num_shards):
        shard_dir = root / f"shard_{shard_idx}"
        prediction_path = shard_dir / "instances.omnisteval.jsonl"
        audit_path = shard_dir / "turn_audit.jsonl"
        summary_path = shard_dir / "run_summary.json"
        if not all(path.is_file() for path in (prediction_path, audit_path, summary_path)):
            raise ValueError(f"shard {shard_idx} is missing prediction, audit, or summary output")

        expected_ids = [_record_id(row) for row in partition_records(records, shard_idx, num_shards)]
        predictions = _read_jsonl(prediction_path)
        observed_ids = [_prediction_id(row) for row in predictions]
        if observed_ids != expected_ids:
            raise ValueError(
                f"shard {shard_idx} prediction coverage/order mismatch: "
                f"expected {len(expected_ids)} rows, got {len(observed_ids)}"
            )

        audits = _read_jsonl(audit_path)
        expected_audit_ids = []
        expected_audits: Dict[str, list[Dict[str, Any]]] = {}
        for audit in audits:
            utt_id = str(audit.get("utt_id") or "")
            if utt_id not in expected_ids:
                raise ValueError(f"shard {shard_idx} contains unexpected audit ID {utt_id!r}")
            expected_audit_ids.append(utt_id)
            expected_audits.setdefault(utt_id, []).append(audit)
        if list(expected_audits) != expected_ids:
            raise ValueError(f"shard {shard_idx} audit coverage mismatch")
        for utt_id in expected_ids:
            utt_rows = expected_audits[utt_id]
            turn_indices = [int(row.get("turn_idx", -1)) for row in utt_rows]
            final_flags = [bool(row.get("is_final_turn", False)) for row in utt_rows]
            if turn_indices != list(range(len(utt_rows))) or final_flags != [
                False
            ] * (len(utt_rows) - 1) + [True]:
                raise ValueError(f"shard {shard_idx} has invalid turn sequence for {utt_id}")
        if expected_audit_ids != [
            utt_id for expected_id in expected_ids for utt_id in [expected_id] * len(expected_audits[expected_id])
        ]:
            raise ValueError(f"shard {shard_idx} audit rows are not in utterance order")

        shard_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        shard_summaries.append(shard_summary)
        for utt_id, prediction in zip(observed_ids, predictions):
            merged_predictions[utt_id] = prediction
        merged_audits.update(expected_audits)

    summary_keys = ("policy", "tgt_lang", "chunk_ms")
    config_defaults = {
        "streaming_prompt_mode": "standard",
        "whisper_padding_mask": False,
        "whisper_left_context_ms": -1,
        "whisper_do_normalize": False,
    }
    run_config = {
        key: shard_summaries[0].get(key, config_defaults.get(key))
        for key in (*summary_keys, *config_defaults)
    }
    if any(
        {
            key: summary.get(key, config_defaults.get(key))
            for key in (*summary_keys, *config_defaults)
        }
        != run_config
        for summary in shard_summaries
    ):
        raise ValueError("shard run configurations do not match")
    decode_keys = ("multiturn_adapter_dir", "external_tail_truncation_enabled", "max_new_tokens", "defer_empty",
                   "acoustic_mode", "acoustic_parameters", "acoustic_tree_sha256", "c2_sha256",
                   "empty_wait_turns", "recovery_stop_ceiling", "recovery_candidate_floor")
    decode_configs = [
        {key: item[key] for key in decode_keys if key in item}
        for item in shard_summaries
    ]
    if any(config != decode_configs[0] for config in decode_configs):
        raise ValueError("shard run configurations do not match")
    ddev_keys = ("frozen_protocol_sha256", "fixed_schedule_sha256", "fixed_schedule_name")
    ddev_config = {key: shard_summaries[0].get(key) for key in ddev_keys}
    if any({key: item.get(key) for key in ddev_keys} != ddev_config for item in shard_summaries):
        raise ValueError("shard D_dev frozen inputs do not match")
    parameter_rows = [item.get("ddev_parameter_receipts") for item in shard_summaries]
    if any(row is not None for row in parameter_rows):
        if any(row is None for row in parameter_rows):
            raise ValueError("D_dev parameter receipts are missing from a shard")
        combined_parameters = {}
        for row in parameter_rows:
            if set(combined_parameters) & set(row):
                raise ValueError("Repeated sample in shard D_dev parameter receipts")
            combined_parameters.update(row)
        if set(combined_parameters) != set(manifest_ids):
            raise ValueError("Merged D_dev parameter receipts differ from manifest coverage")
    if set(merged_predictions) != set(manifest_ids):
        raise ValueError("merged prediction coverage does not match manifest")

    ordered_audits = [row for utt_id in manifest_ids for row in merged_audits[utt_id]]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "instances.omnisteval.jsonl").write_text(
        "".join(json.dumps(merged_predictions[utt_id], ensure_ascii=False) + "\n" for utt_id in manifest_ids),
        encoding="utf-8",
    )
    (output / "turn_audit.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered_audits),
        encoding="utf-8",
    )
    summary = summarize_stage1_run(
        records,
        ordered_audits,
        **run_config,
        peak_mem_gb=max(float(item.get("peak_mem_gb", 0.0)) for item in shard_summaries),
    )
    summary["num_shards"] = num_shards
    summary.update(decode_configs[0])
    summary.update({key: value for key, value in ddev_config.items() if value is not None})
    if parameter_rows[0] is not None:
        summary["ddev_parameter_receipts"] = combined_parameters
        summary["ddev_calibration_folds"] = {
            str(fold): sum(int(item.get("ddev_calibration_folds", {}).get(str(fold), 0))
                           for item in shard_summaries) for fold in range(5)
        }
        summary["uncalibrated_default_fallback_count"] = sum(
            int(item.get("uncalibrated_default_fallback_count", 0)) for item in shard_summaries)
    if ddev_config["fixed_schedule_name"] is not None:
        summary["fixed_schedule_planned_old_frames"] = sum(
            int(item.get("fixed_schedule_planned_old_frames", 0)) for item in shard_summaries)
    (output / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary

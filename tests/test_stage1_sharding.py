import json

import pytest

from stage01.stage1_sharding import (
    merge_stage1_shards,
    partition_records,
    summarize_stage1_run,
)


def test_partition_records_uses_stable_stride_and_covers_each_row_once():
    records = [{"id": f"utt_{index}"} for index in range(7)]

    shards = [partition_records(records, shard_idx, 3) for shard_idx in range(3)]

    assert [[record["id"] for record in shard] for shard in shards] == [
        ["utt_0", "utt_3", "utt_6"],
        ["utt_1", "utt_4"],
        ["utt_2", "utt_5"],
    ]
    assert sorted(record["id"] for shard in shards for record in shard) == [
        f"utt_{index}" for index in range(7)
    ]


@pytest.mark.parametrize(
    ("shard_idx", "num_shards"),
    [(-1, 2), (2, 2), (0, 0), (0, -1)],
)
def test_partition_records_rejects_invalid_shard_coordinates(shard_idx, num_shards):
    with pytest.raises(ValueError):
        partition_records([], shard_idx, num_shards)


def test_summary_counts_final_received_frames_and_per_utterance_budget_quantiles():
    records = [{"id": "utt_a"}, {"id": "utt_b"}, {"id": "utt_c"}]
    audits = [
        {"utt_id": "utt_a", "turn_idx": 0, "is_final_turn": False, "actual_resubmitted_old_frames": 0},
        {"utt_id": "utt_a", "turn_idx": 1, "is_final_turn": False, "actual_resubmitted_old_frames": 0},
        {"utt_id": "utt_a", "turn_idx": 2, "is_final_turn": True, "actual_resubmitted_old_frames": 2},
        {"utt_id": "utt_b", "turn_idx": 0, "is_final_turn": False, "actual_resubmitted_old_frames": 2},
        {"utt_id": "utt_b", "turn_idx": 1, "is_final_turn": True, "actual_resubmitted_old_frames": 0},
        {"utt_id": "utt_c", "turn_idx": 0, "is_final_turn": False, "actual_resubmitted_old_frames": 2},
        {"utt_id": "utt_c", "turn_idx": 1, "is_final_turn": False, "actual_resubmitted_old_frames": 4},
        {"utt_id": "utt_c", "turn_idx": 2, "is_final_turn": True, "actual_resubmitted_old_frames": 3},
    ]

    summary = summarize_stage1_run(
        records,
        audits,
        policy="fixed_holdback",
        tgt_lang="zh",
        chunk_ms=1000,
        peak_mem_gb=0.0,
    )

    assert summary["total_actual_resubmitted_old_frames"] == 13
    assert summary["final_turn_received_old_frames"] == 5
    assert summary["actual_mean_resubmitted_old_frames"] == pytest.approx(2.6)
    assert summary["per_utt_mean_resubmitted_quantiles"] == {
        "min": 1.0,
        "p25": 1.5,
        "p50": 2.0,
        "p75": 3.25,
        "max": 4.5,
    }


def test_summary_counts_deferred_empty_audio_separately():
    rows = [
        dict(utt_id="a", turn_idx=0, is_final_turn=False, actual_resubmitted_old_frames=0,
             defer_empty=True, deferred_empty_frames=48),
        dict(utt_id="a", turn_idx=1, is_final_turn=False, actual_resubmitted_old_frames=48,
             defer_empty=True, deferred_empty_frames=96),
        dict(utt_id="a", turn_idx=2, is_final_turn=True, actual_resubmitted_old_frames=96,
             defer_empty=True, deferred_empty_frames=0, drained_empty_frames=96),
    ]
    summary = summarize_stage1_run(
        [{"id": "a"}], rows, policy="fixed_holdback", tgt_lang="zh",
        chunk_ms=960, peak_mem_gb=0.0)
    assert summary["defer_empty"] is True
    assert summary["deferred_empty_turns"] == 2
    assert summary["deferred_empty_frames"] == 144
    assert summary["total_actual_resubmitted_old_frames"] == 144


def _write_shard(shard_dir, records, prediction_prefix):
    shard_dir.mkdir(parents=True)
    predictions = []
    audits = []
    for record in records:
        utt_id = record["id"]
        predictions.append({"index": utt_id, "prediction": prediction_prefix + utt_id})
        audits.extend(
            [
                {
                    "utt_id": utt_id,
                    "turn_idx": 0,
                    "is_final_turn": False,
                    "actual_resubmitted_old_frames": 0,
                    "planned_retain_frames": 0,
                    "turn_compute_ms": 10.0,
                },
                {
                    "utt_id": utt_id,
                    "turn_idx": 1,
                    "is_final_turn": True,
                    "actual_resubmitted_old_frames": 0,
                    "planned_retain_frames": 0,
                    "turn_compute_ms": 12.0,
                },
            ]
        )
    for filename, rows in (
        ("instances.omnisteval.jsonl", predictions),
        ("turn_audit.jsonl", audits),
    ):
        (shard_dir / filename).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    (shard_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "policy": "no_retain",
                "tgt_lang": "zh",
                "chunk_ms": 1000,
                "peak_mem_gb": 3.0,
            }
        ),
        encoding="utf-8",
    )


def test_merge_stage1_shards_restores_manifest_order_and_recomputes_summary(tmp_path):
    records = [{"id": f"utt_{index}"} for index in range(5)]
    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    _write_shard(shard_root / "shard_0", [records[0], records[2], records[4]], "p0:")
    _write_shard(shard_root / "shard_1", [records[1], records[3]], "p1:")
    output_dir = tmp_path / "merged"

    summary = merge_stage1_shards(
        records,
        shard_root,
        output_dir,
        num_shards=2,
    )

    merged_predictions = [
        json.loads(line)
        for line in (output_dir / "instances.omnisteval.jsonl").read_text().splitlines()
    ]
    merged_audits = [
        json.loads(line)
        for line in (output_dir / "turn_audit.jsonl").read_text().splitlines()
    ]
    assert [row["index"] for row in merged_predictions] == [record["id"] for record in records]
    assert [row["prediction"] for row in merged_predictions] == [
        "p0:utt_0",
        "p1:utt_1",
        "p0:utt_2",
        "p1:utt_3",
        "p0:utt_4",
    ]
    assert [row["utt_id"] for row in merged_audits] == [
        record["id"] for record in records for _turn in range(2)
    ]
    assert summary["num_utterances"] == 5
    assert summary["num_total_turns"] == 10
    assert summary["peak_mem_gb"] == 3.0


def test_merge_stage1_shards_fails_closed_on_missing_prediction(tmp_path):
    records = [{"id": "utt_0"}, {"id": "utt_1"}]
    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    _write_shard(shard_root / "shard_0", [records[0]], "p0:")
    _write_shard(shard_root / "shard_1", [], "p1:")
    (shard_root / "shard_1" / "instances.omnisteval.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="coverage"):
        merge_stage1_shards(
            records,
            shard_root,
            tmp_path / "merged",
            num_shards=2,
        )


def test_merge_stage1_shards_rejects_mixed_streaming_prompt_modes(tmp_path):
    records = [{"id": "utt_0"}, {"id": "utt_1"}]
    shard_root = tmp_path / "shards"
    shard_root.mkdir()
    _write_shard(shard_root / "shard_0", [records[0]], "p0:")
    _write_shard(shard_root / "shard_1", [records[1]], "p1:")
    summary_path = shard_root / "shard_1" / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["streaming_prompt_mode"] = "new_speech_only"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="run configurations do not match"):
        merge_stage1_shards(
            records,
            shard_root,
            tmp_path / "merged",
            num_shards=2,
        )


@pytest.mark.parametrize("config_key,config_value", [
    ("whisper_padding_mask", True),
    ("whisper_left_context_ms", 0),
    ("whisper_do_normalize", True),
    ("multiturn_adapter_dir", "/different/adapter"),
    ("external_tail_truncation_enabled", False),
    ("max_new_tokens", 128),
    ("empty_wait_turns", 2),
    ("recovery_stop_ceiling", 0.60),
    ("recovery_candidate_floor", 0.05),
    ("acoustic_mode", "balanced"),
    ("acoustic_parameters", {"penalty": 80}),
    ("acoustic_tree_sha256", {"position.joblib": "a"*64}),
    ("c2_sha256", "b"*64),
])
def test_merge_rejects_mixed_inference_protocols(tmp_path, config_key, config_value):
    records = [{"id": "a"}, {"id": "b"}]
    root = tmp_path / "shards"
    _write_shard(root / "shard_0", records[:1], "")
    _write_shard(root / "shard_1", records[1:], "")
    path = root / "shard_1" / "run_summary.json"
    summary = json.loads(path.read_text())
    summary[config_key] = config_value
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="configurations do not match"):
        merge_stage1_shards(records, root, tmp_path / "merged", num_shards=2)

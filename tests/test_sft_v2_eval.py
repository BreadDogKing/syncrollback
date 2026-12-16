import hashlib
import json

import pytest
import soundfile

from stage01 import sft_v2_eval as evaluator


SPLITS = {"sanity15": 15, "holdout20": 20}
STEPS = (64, 128, 250, 500, 1000)
ARMS = ("base_v2", *(f"step_{step}" for step in STEPS))
TEXT = "这是一次测试。"


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8")


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _turn(uid, index, text, reason="eos"):
    final = index == 1
    cap = reason != "eos"
    count = 48 if cap else len(text)
    frames = 10 if final else 48
    return {
        "utt_id": uid, "turn_idx": index, "is_final_turn": final, "policy": "no_retain",
        "end_of_speech_prompt": final,
        "chunk_start_ms": 960 if final else 0, "chunk_end_ms": 1160 if final else 960,
        "num_audio_frames_in_turn": frames, "committed_audio_frames": frames,
        "planned_retain_frames": 0, "actual_resubmitted_old_frames": 0,
        "external_rule_truncated": False, "stop_reason": reason, "model_emitted_eos": not cap,
        "immediate_eos_wait": not count, "accepted_tokens": count, "raw_draft_tokens": count,
        "accepted_text": text, "char_start": len(TEXT) if final else 0,
        "char_end": len(TEXT) if final else len(text), "turn_compute_ms": 10.0,
    }


@pytest.fixture
def r1_ledgers(tmp_path, monkeypatch):
    """Use the frozen ledgers when present, or isolated fixtures in the public package."""
    if (evaluator.PILOT_R1 / "npu_run").is_dir():
        return
    root = tmp_path / "synthetic_r1"
    for split in SPLITS:
        path = root / "npu_run" / f"{split}_base" / "turn_audit.jsonl"
        path.parent.mkdir(parents=True)
        _write_rows(path, [_turn("example", 0, ""), _turn("example", 1, TEXT)])
        monkeypatch.setitem(evaluator.R1_BASE_LEDGER_SHA256, split, _sha(path))
    monkeypatch.setattr(evaluator, "PILOT_R1", root)


@pytest.fixture
def artifacts(tmp_path, monkeypatch, r1_ledgers):
    root = tmp_path / "npu_run"
    root.mkdir()
    (root / "train").mkdir()
    audio = tmp_path / "original.wav"
    soundfile.write(audio, [0.0] * (16000 * 2), 16000)
    for step in STEPS:
        checkpoint = root / "train" / f"step_{step}"
        checkpoint.mkdir()
        (checkpoint / "lora").mkdir()
        files = ("lora/adapter_config.json", "lora/adapter_model.safetensors", "speech_adapter.safetensors")
        for name in files:
            (checkpoint / name).write_text(f"{name}-{step}")
        _write(checkpoint / "checkpoint.json", {
            "format": "joint_sft_v2", "weights_only": True, "optimizer_step": step,
            "train_manifest_sha256": "a" * 64, "files_sha256": {name: _sha(checkpoint / name) for name in files},
            "protocol": {"streaming_prompt_mode": "standard", "whisper_left_context_ms": 15000,
                         "whisper_do_normalize": True, "whisper_padding_mask": False,
                         "explicit_end_of_speech": True},
        })
    manifests = {}
    for split, size in SPLITS.items():
        ids = [f"{split}-{idx:02}" for idx in range(size)]
        manifests[split] = tmp_path / f"{split}.jsonl"
        _write_rows(manifests[split], [
            {"id": uid, "wav_path": str(audio), "offset_sec": 0.1, "duration_sec": 1.16,
             "source_text": "This is a test.", "target_text": TEXT} for uid in ids
        ])
        for arm in ARMS:
            directory = root / f"{split}_{arm}"
            directory.mkdir()
            _write(directory / "run_summary.json", {
                "explicit_end_of_speech": True, "whisper_left_context_ms": 15000,
                "whisper_do_normalize": True, "whisper_padding_mask": False,
                "policy": "no_retain", "streaming_prompt_mode": "standard", "tgt_lang": "zh",
                "chunk_ms": 960, "max_new_tokens": 48, "external_tail_truncation_enabled": False,
                "num_utterances": size, "num_total_turns": 2 * size, "num_non_final_turns": size,
                "total_actual_resubmitted_old_frames": 0, "final_turn_received_old_frames": 0,
                "multiturn_adapter_dir": None, "shard_idx": 0, "num_shards": 1,
                "joint_sft_checkpoint": None if arm == "base_v2" else str(root / "train" / arm),
            })
            _write_rows(directory / "turn_audit.jsonl", [
                turn for uid in ids for turn in (_turn(uid, 0, TEXT), _turn(uid, 1, ""))
            ])
            _write_rows(directory / "instances.omnisteval.jsonl", [
                {"index": uid, "prediction": TEXT, "source_length": 1160, "units": list(TEXT),
                 "delays": [960] * len(TEXT), "elapsed": [970] * len(TEXT)} for uid in ids
            ])
    monkeypatch.setattr(evaluator, "FROZEN_SHA256", {s: _sha(path) for s, path in manifests.items()})
    return root, manifests


def _evaluate(artifacts):
    root, manifests = artifacts
    return evaluator.evaluate(root, manifests["sanity15"], manifests["holdout20"])


def test_full_matched_splits_local_laal_and_pending_reviews(artifacts):
    report = _evaluate(artifacts)
    assert report["confirm50_opened"] is False
    assert report["selection_ready"] is False
    assert report["human_review"]["status"] == report["xcomet"]["status"] == "pending"
    assert report["candidates"]["step_64"]["automatic_pass"]
    for split, size in SPLITS.items():
        base = report["splits"][split]["arms"]["base_v2"]
        assert len(base["per_utterance"]) == size
        assert base["metrics"]["CA_sample_mean_emit_ms"] == 970
        assert base["metrics"]["CA_LAAL_ms"] == pytest.approx(970 - 1160 * 3 / 7)
        assert base["metrics"]["immediate_empty_eos_turns"] == size
        assert base["per_utterance"][0]["turns"][1]["chunk_end_ms"] == 1160
        assert base["per_utterance"][0]["turns"][1]["ca_finish_ms"] == 1170


def test_r1_empty_eos_comparison_is_descriptive_and_hash_pinned(r1_ledgers, monkeypatch):
    for split in SPLITS:
        summary = evaluator.r1_wait_reference(split)
        assert summary["descriptive_only"] is True
        assert len(summary["ledger"]["sha256"]) == 64
        assert 0 <= summary["nonfinal_immediate_empty_eos_rate"] <= 1
        monkeypatch.setitem(evaluator.R1_BASE_LEDGER_SHA256, split, "0" * 64)
        with pytest.raises(ValueError, match="frozen r1"):
            evaluator.r1_wait_reference(split)


def test_evaluate_command_refuses_confirmation_input_before_parsing(artifacts, tmp_path, capsys):
    root, manifests = artifacts
    prohibited = tmp_path / "confirm50.jsonl"
    prohibited.write_text("intentionally not JSON")
    output = tmp_path / "evaluation.json"
    assert evaluator.main(["evaluate", "--run-root", str(root), "--sanity-manifest", str(prohibited),
                           "--holdout-manifest", str(manifests["holdout20"]), "--output", str(output)]) == 1
    assert "does not read Confirm50" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("field,value", [("explicit_end_of_speech", None),
    ("whisper_left_context_ms", 0), ("whisper_do_normalize", 1),
    ("whisper_padding_mask", True), ("policy", "fixed_holdback"),
    ("external_tail_truncation_enabled", True), ("max_new_tokens", 96)])
def test_wrong_runner_configuration_fails_closed(artifacts, field, value):
    summary = artifacts[0] / "sanity15_step_128" / "run_summary.json"
    data = json.loads(summary.read_text())
    data[field] = value
    _write(summary, data)
    with pytest.raises(ValueError, match=field):
        _evaluate(artifacts)


@pytest.mark.parametrize("field,value", [("actual_resubmitted_old_frames", 1),
    ("planned_retain_frames", 1), ("external_rule_truncated", True), ("accepted_tokens", 1),
    ("chunk_end_ms", 901), ("immediate_eos_wait", True), ("turn_compute_ms", -1),
    ("end_of_speech_prompt", True)])
def test_invalid_turn_ledger_fails_closed(artifacts, field, value):
    path = artifacts[0] / "sanity15_step_128" / "turn_audit.jsonl"
    rows = _rows(path)
    rows[0][field] = value
    _write_rows(path, rows)
    with pytest.raises(ValueError, match=field):
        _evaluate(artifacts)


@pytest.mark.parametrize("kind", ["manifest", "missing_prediction", "duplicate_turn", "forged_elapsed"])
def test_full_manifest_prediction_and_turn_coverage_required(artifacts, kind):
    root, manifests = artifacts
    directory = root / "holdout20_step_1000"
    if kind == "manifest":
        path = manifests["holdout20"]
        _write_rows(path, _rows(path)[:-1])
    elif kind == "duplicate_turn":
        path = directory / "turn_audit.jsonl"
        rows = _rows(path)
        rows[-1] = rows[-2]
        _write_rows(path, rows)
    else:
        path = directory / "instances.omnisteval.jsonl"
        rows = _rows(path)
        if kind == "missing_prediction":
            rows.pop()
        else:
            rows[-1]["elapsed"] = [900] * len(TEXT)
        _write_rows(path, rows)
    with pytest.raises(ValueError):
        _evaluate(artifacts)


def test_matching_metadata_elsewhere_cannot_impersonate_declared_training_path(artifacts):
    root, _ = artifacts
    unexpected = root / "step_64"
    (root / "train" / "step_64").rename(unexpected)
    for split in SPLITS:
        summary = root / f"{split}_step_64" / "run_summary.json"
        _write(summary, dict(json.loads(summary.read_text()), joint_sft_checkpoint=str(unexpected)))
    with pytest.raises(ValueError, match="train/step_64"):
        _evaluate(artifacts)


def test_empty_base_is_not_a_latency_win_and_caps_are_not_natural_eos(artifacts):
    root, _ = artifacts
    base = root / "sanity15_base_v2"
    turns_path = base / "turn_audit.jsonl"
    turns = _rows(turns_path)
    uid = turns[0]["utt_id"]
    turns[:2] = [_turn(uid, 0, ""), dict(_turn(uid, 1, ""), char_start=0, char_end=0)]
    _write_rows(turns_path, turns)
    predictions = base / "instances.omnisteval.jsonl"
    rows = _rows(predictions)
    rows[0].update(prediction="", units=[], delays=[], elapsed=[])
    _write_rows(predictions, rows)
    candidate = root / "sanity15_step_64" / "turn_audit.jsonl"
    turns = _rows(candidate)
    turns[0] = _turn(uid, 0, TEXT, "max_tokens")
    turns[1] = _turn(uid, 1, "", "end_of_stream")
    _write_rows(candidate, turns)
    report = _evaluate(artifacts)
    split = report["splits"]["sanity15"]
    before, after = (split["arms"][name] for name in ("base_v2", "step_64"))
    assert before["per_utterance"][0]["CA_sample_mean_emit_ms"] is None
    assert before["metrics"]["CA_sample_mean_emit_ms"] == 970
    assert before["metrics"]["latency_utterances"] == 14
    assert after["metrics"]["max_cap_turns"] == 2
    assert after["metrics"]["natural_eos_turns"] == 28
    assert after["metrics"]["final_max_cap_turns"] == 1
    assert not report["candidates"]["step_64"]["automatic_pass"]
    assert not split["paired"]["step_64"]["checks"]["matched_latency_denominator"]


@pytest.fixture
def review_inputs(artifacts, tmp_path):
    report = _evaluate(artifacts)
    evaluation_path = tmp_path / "evaluation.json"
    _write(evaluation_path, report)
    human_rows, xcomet_rows = [], []
    for split in SPLITS:
        arms = report["splits"][split]["arms"]
        for arm in ARMS:
            for idx, row in enumerate(arms[arm]["per_utterance"]):
                xcomet = {"split": split, "arm": arm, "id": row["id"], "evidence_sha256": row["evidence_sha256"]}
                xcomet_rows.append(dict(xcomet, score=0.6))
                human_rows.append(dict(xcomet, reviewer="bilingual-reviewer", rationale="Compared source and history.",
                    history_protocol="actual_committed_prefix", source_verified=True,
                    immediate_eos_reviews=[{"turn_idx": 1, "decision": "should_wait"}],
                    true_repeat=False, material_omission=arm == "base_v2" and idx == 0,
                    final_turn_omission=False, critical_error=False,
                    key_recovery_turn=0 if arm != "base_v2" and idx == 0 else None))
    human_path = tmp_path / "human.json"
    _write(human_path, {"evaluation_sha256": _sha(evaluation_path), "rows": human_rows})
    weights = tmp_path / "xcomet.ckpt"
    weights.write_bytes(b"synthetic scorer provenance only")
    xcomet_path = tmp_path / "xcomet.json"
    _write(xcomet_path, {"evaluation_sha256": _sha(evaluation_path), "model": "Unbabel/XCOMET-XL",
                         "aggregation": "utterance_arithmetic_mean", "protocol_version": "test-1",
                         "weights": {"path": str(weights), "sha256": _sha(weights)}, "rows": xcomet_rows})
    return evaluation_path, human_path, xcomet_path


def test_lock_selects_deterministically_and_records_joint_weights(review_inputs, artifacts):
    selection = evaluator.select(*review_inputs)
    assert selection["selected"]["arm"] == "step_64"
    assert selection["selected"]["checkpoint"]["metadata"]["optimizer_step"] == 64
    assert selection["selected"]["checkpoint"]["files"]["speech_adapter.safetensors"]["sha256"] == _sha(
        artifacts[0] / "train" / "step_64" / "speech_adapter.safetensors")
    assert selection["scoring"]["xcomet"]["model"] == "Unbabel/XCOMET-XL"
    assert selection["confirm50_opened"] is False
    assert selection["reviews"]["human_review"]["arms"]["step_64"]["key_recoveries"] == 2


@pytest.mark.parametrize("tamper", ["incomplete_human", "wrong_history", "incomplete_xcomet",
    "changed_weights", "changed_ledger"])
def test_lock_rejects_missing_or_drifted_evidence(review_inputs, artifacts, tamper):
    evaluation, human, xcomet = review_inputs
    root, _ = artifacts
    if tamper in ("incomplete_human", "wrong_history", "incomplete_xcomet"):
        path = xcomet if tamper == "incomplete_xcomet" else human
        data = json.loads(path.read_text())
        if tamper == "wrong_history":
            data["rows"][0]["evidence_sha256"] = "0" * 64
        else:
            data["rows"].pop()
        _write(path, data)
    else:
        path = (root / "train" / "step_64" / "speech_adapter.safetensors" if tamper == "changed_weights" else
                root / "sanity15_base_v2" / "turn_audit.jsonl")
        with path.open("a") as stream:
            stream.write("\n")
    with pytest.raises(ValueError):
        evaluator.select(evaluation, human, xcomet)


def test_review_reports_final_only_recovery_separately_and_does_not_score_it(review_inputs, artifacts):
    evaluation, human, xcomet = review_inputs
    for split in SPLITS:
        arm_dir = artifacts[0] / f"{split}_step_64"
        ledger = arm_dir / "turn_audit.jsonl"
        turns = _rows(ledger)
        prefix, suffix = TEXT[:-1], TEXT[-1:]
        turns[0] = _turn(turns[0]["utt_id"], 0, prefix)
        turns[1] = dict(_turn(turns[1]["utt_id"], 1, suffix), char_start=len(prefix))
        _write_rows(ledger, turns)
        predictions = arm_dir / "instances.omnisteval.jsonl"
        instances = _rows(predictions)
        instances[0]["delays"][-1] = 1160
        instances[0]["elapsed"][-1] = 1170
        _write_rows(predictions, instances)
    refreshed = _evaluate(artifacts)
    _write(evaluation, refreshed)
    data = json.loads(human.read_text())
    data["evaluation_sha256"] = _sha(evaluation)
    for row in data["rows"]:
        if row["arm"] == "step_64" and row["key_recovery_turn"] is not None:
            row["key_recovery_turn"] = 1
            row["immediate_eos_reviews"] = []
            evidence = refreshed["splits"][row["split"]]["arms"][row["arm"]]["per_utterance"][0]
            row["evidence_sha256"] = evidence["evidence_sha256"]
    _write(human, data)
    scores = json.loads(xcomet.read_text())
    scores["evaluation_sha256"] = _sha(evaluation)
    scores["rows"] = [row for row in scores["rows"] if row["arm"] != "step_64"]
    _write(xcomet, scores)
    selection = evaluator.select(evaluation, human, xcomet)
    assert selection["selected"]["arm"] == "step_128"
    reviews = selection["reviews"]
    assert reviews["human_review"]["arms"]["step_64"]["final_only_recoveries"] == 2
    assert "step_64" not in reviews["xcomet"]["arms"]


def test_review_without_scores_stays_pending_and_no_eligible_arm_never_writes_lock(review_inputs, tmp_path):
    evaluation, human, xcomet = review_inputs
    review = tmp_path / "review.json"
    inputs = ["--evaluation", str(evaluation), "--human-review", str(human)]
    assert evaluator.main(["review", *inputs, "--output", str(review)]) == 0
    assert json.loads(review.read_text())["xcomet"]["status"] == "pending"

    scores = json.loads(xcomet.read_text())
    for row in scores["rows"]:
        if row["arm"] != "base_v2":
            row["score"] = 0.5
    _write(xcomet, scores)
    lock = tmp_path / "selection.json"
    assert evaluator.main(["lock", *inputs, "--xcomet", str(xcomet), "--output", str(lock)]) != 0
    assert not lock.exists()


def test_xcomet_comparison_is_paired_per_split_and_lock_is_write_once(review_inputs, tmp_path):
    evaluation, human, xcomet = review_inputs
    scores = json.loads(xcomet.read_text())
    for row in scores["rows"]:
        if row["arm"] == "step_64":
            row["score"] = 0.5 if row["split"] == "sanity15" else 0.7
    _write(xcomet, scores)
    output = tmp_path / "selection.json"
    args = ["lock", "--evaluation", str(evaluation), "--human-review", str(human),
            "--xcomet", str(xcomet), "--output", str(output)]
    assert evaluator.main(args) == 0
    prior = output.read_bytes()
    assert json.loads(prior)["selected"]["arm"] == "step_128"
    assert evaluator.main(args) != 0
    assert output.read_bytes() == prior

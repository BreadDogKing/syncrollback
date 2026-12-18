import json
from hashlib import sha256
import wave
import pytest
from stage01.ddev_review import (
    advance_history_packet, export_history_stage, fixed_schedules, history_packet,
    resolve_ddev_run_config, validate_calibration,
)


def test_history_prefix_redaction_and_exact_trajectory_dedup(tmp_path):
    src = tmp_path/"source.wav"
    with wave.open(str(src), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(bytes(range(16)))
    def turns(prefix):
        return [dict(turn_idx=i, end_sample=(i+1)*4, accepted_text=t, policy="sensitive",
                     raw_draft_ids=[31]) for i,t in enumerate((prefix,"文"))]
    dest = tmp_path/"packet"
    arm1=turns("译"); arm1[0]["raw_draft_text"]="未采纳草稿"
    record={"case":{"arm1":arm1,"arm2":turns("译"),"arm3":turns("")}}
    assert history_packet(record,{"case":src},dest,seed=5)==3
    packet=tmp_path/"stage0.zip"
    export_history_stage(dest,0,packet)
    from zipfile import ZipFile
    with ZipFile(packet) as archive:
        assert archive.testzip() is None
        assert "private_queue.json" not in archive.namelist()
        assert not any("stage_001" in name for name in archive.namelist())
        raw=archive.read("reader1.json").decode()
        assert not any(k in raw for k in ("sensitive","arm1","raw_draft","source.wav"))
        rows=json.loads(raw)
    assert not (dest/"blind/stage_001").exists()
    for row in rows:
        with wave.open(str(dest/"blind/stage_000"/row["audio"])) as f:
            assert f.getnframes() == 4
    assert "未采纳草稿" in raw
    private=json.loads((dest/"private_key.json").read_text())
    raw_case=next(row["case_id"] for row in rows if row["current"]=="未采纳草稿")
    assert any(link["candidate_role"]=="raw_draft" for link in private[raw_case]["links"])
    incomplete=[]
    for reviewer in (1,2):
        returned=json.loads((dest/f"blind/stage_000/reader{reviewer}.json").read_text())
        incomplete.extend(returned)
    for row in incomplete: row.update(status="COMPLETE", safety="safe", notes="有据")
    first=tmp_path/"reader1_return.json"; second=tmp_path/"reader2_return.json"
    first.write_text(json.dumps(incomplete[:len(rows)],ensure_ascii=False))
    second.write_text(json.dumps(incomplete[len(rows):len(rows)+1],ensure_ascii=False))
    with pytest.raises(ValueError,match="complete the current stage"):
        advance_history_packet(dest,first,second,{"case":src})
    for reviewer in (1,2):
        returned=json.loads((dest/f"blind/stage_000/reader{reviewer}.json").read_text())
        for row in returned: row.update(status="COMPLETE", safety="safe", notes="依据")
        (dest/f"blind/stage_000/reader{reviewer}.json").write_text(
            json.dumps(returned,ensure_ascii=False))
    assert advance_history_packet(dest,dest/"blind/stage_000/reader1.json",
                                  dest/"blind/stage_000/reader2.json",{"case":src})=="1"
    export_history_stage(dest,1,tmp_path/"stage1.zip")
    with ZipFile(tmp_path/"stage1.zip") as archive:
        rows=json.loads(archive.read("reader1.json"))
    assert sorted(r["history"] for r in rows) == [[""], ["译"]]
    for row in rows:
        with wave.open(str(dest/"blind/stage_001"/row["audio"])) as f:
            assert f.getnframes()==8


def test_folds_reject_leakage_and_fixed_matches_each_arm():
    folds = {str(i):i%5 for i in range(40)}
    calibrated = {k:dict(heldout_fold=k, fit_talks=[t for t,v in folds.items() if v!=k],
                         low=.4, high=4, tau_commit=.5) for k in range(5)}
    validate_calibration(folds,calibrated)
    calibrated[0]["fit_talks"][0]="0"
    with pytest.raises(ValueError, match="leakage"):
        validate_calibration(folds,calibrated)
    arms = ["probe_only","semantic_only","sync_holdback_no_trunc","sync_rollback_full"]
    records = {arm:{"s":[dict(actual_resubmitted_old_frames=0, R_frames=i, is_final_turn=False),
                         dict(actual_resubmitted_old_frames=i, R_frames=0, is_final_turn=True)]}
               for i,arm in enumerate(arms,1)}
    assert [r["s"] for r in fixed_schedules(records,{"s":"all"}).values()] == [[1],[2],[3],[4]]


def test_run_config_resolves_only_frozen_fold_thresholds_and_arm_quotas():
    folds = {f"talk-{i}": i % 5 for i in range(40)}
    calibration = {k:dict(heldout_fold=k, fit_talks=[t for t,v in folds.items() if v!=k],
                          low=.2, high=4.7, tau_commit=.4)
                   for k in range(5)}
    for row in calibration.values():
        row["fit_talks_sha256"] = sha256("\n".join(sorted(row["fit_talks"])).encode()).hexdigest()
    records = [{"id":"utt-a", "talk":"talk-0"}, {"id":"utt-b", "talk":"talk-1"}]
    protocol = {"folds":folds, "fold_calibration":calibration}
    schedules = {"Fixed@probe_only":{"utt-a":[3], "utt-b":[5]}}
    parameters, quotas = resolve_ddev_run_config(
        records, protocol, fixed_schedule=schedules, fixed_schedule_arm="probe_only")
    assert parameters["utt-a"]["tau_commit"] == .4
    assert parameters["utt-a"]["fit_talks_sha256"] == calibration[0]["fit_talks_sha256"]
    assert parameters["utt-b"]["fold"] == 1
    assert quotas == {"utt-a":[3], "utt-b":[5]}
    with pytest.raises(ValueError, match="sample IDs"):
        resolve_ddev_run_config(records, protocol,
                                fixed_schedule={"Fixed@probe_only":{"utt-a":[3]}},
                                fixed_schedule_arm="probe_only")


def test_fold_calibration_rejects_invalid_threshold_ranges_and_wrong_fold():
    folds = {str(i):i%5 for i in range(40)}
    calibrated = {k:dict(heldout_fold=k, fit_talks=[t for t,v in folds.items() if v!=k],
                         low=.4, high=4, tau_commit=.5) for k in range(5)}
    validate_calibration(folds, calibrated)
    calibrated[0]["high"] = float("inf")
    with pytest.raises(ValueError, match="threshold"):
        validate_calibration(folds, calibrated)
    calibrated[0]["high"] = .6
    calibrated[0]["heldout_fold"] = 1
    with pytest.raises(ValueError, match="leakage"):
        validate_calibration(folds, calibrated)
    calibrated[0]["heldout_fold"] = 0
    calibrated[0]["fit_talks_sha256"] = "wrong"
    with pytest.raises(ValueError, match="hash"):
        validate_calibration(folds, calibrated)


def test_stage_gate_requires_two_safety_decisions_and_final_reconciliation(tmp_path):
    src = tmp_path / "sound.wav"
    with wave.open(str(src), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(bytes(16))
    audio = {"a": src}
    turns = [dict(turn_idx=0, end_sample=4, accepted_text="", raw_draft_text="乙"),
             dict(turn_idx=1, end_sample=8, accepted_text="乙")]
    dest = tmp_path / "review"
    history_packet({"a": {"strategy": turns}}, audio, dest, seed=2)
    for i in range(2):
        paths = []
        for k in (1, 2):
            path = tmp_path / f"return{i}_{k}.json"
            paths.append(path)
            data = json.loads((dest/f"blind/stage_{i:03d}/reader{k}.json").read_text())
            for item in data:
                item.update(status="COMPLETE", safety="safe", notes="有据")
            path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            advance_history_packet(dest, paths[0], paths[0], audio)
        assert advance_history_packet(dest, *paths, audio) == ("1" if i == 0 else "final")
    assert not (dest/"blind/stage_003").exists()
    records = json.loads((dest/"blind/stage_002/reader1.json").read_text())
    assert any(row["history"] == ["", "乙"] and row["current"] == "乙" for row in records)
    assert json.loads((dest/"release_state.json").read_text())["completed_stages"] == ["0", "1"]
    for reader, path in enumerate(paths, 1):
        data = json.loads((dest/f"blind/stage_002/reader{reader}.json").read_text())
        for row in data:
            row.update(status="COMPLETE", notes="复核",
                       recovery=1 if row["turn"] == 0 and row["current"] else "not_applicable",
                       double_translation="no")
        path.write_text(json.dumps(data))
    assert advance_history_packet(dest, *paths, audio) == "complete"
    from stage01.ddev_review import truncation_report
    counts = truncation_report(dest)["strategy"]
    assert counts["false_truncation"] == dict(positive=1, denominator=1, unknown=0)
    assert counts["delay_turns"] == [1]


def test_commit_fit_excludes_heldout_anchors_and_marks_small_sample_fallback():
    from stage01.ddev_review import fit_commit_folds
    folds = {str(i): i % 5 for i in range(40)}
    anchors = {t: [(.1, True), (.8, False)] for t in folds}
    first = fit_commit_folds(folds, anchors)
    assert first[0]["tau_commit"] == .11 and first[0]["positive"] == 32
    for talk in folds:
        if folds[talk] == 0:
            anchors[talk] = [(.99, True)]
    assert fit_commit_folds(folds, anchors)[0] == first[0]
    fallback = fit_commit_folds(folds, {t: [] for t in folds})
    assert all(x["tau_commit"] == .5 and x["uncalibrated_default_fallback"] for x in fallback.values())

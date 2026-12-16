import json
import wave
import pytest
from stage01.ddev_review import fixed_schedules, history_packet, validate_calibration


def test_history_prefix_redaction_and_exact_trajectory_dedup(tmp_path):
    src = tmp_path/"source.wav"
    with wave.open(str(src), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(bytes(range(16)))
    def turns(prefix):
        return [dict(turn_idx=i, end_sample=(i+1)*4, accepted_text=t, policy="sensitive",
                     raw_draft_ids=[31]) for i,t in enumerate((prefix,"文"))]
    dest = tmp_path/"packet"
    assert history_packet({"case":{"arm1":turns("译"),"arm2":turns("译"),"arm3":turns("")}},
                          {"case":src}, dest, seed=5) == 4
    raw = (dest/"blind/reader1.json").read_text()
    assert not any(k in raw for k in ("sensitive","arm1","raw_draft","source.wav"))
    for row in json.loads(raw):
        with wave.open(str(dest/"blind"/row["audio"])) as f:
            assert f.getnframes() == (len(row["history"])+1)*4


def test_folds_reject_leakage_and_fixed_matches_each_arm():
    folds = {str(i):i%5 for i in range(40)}
    calibrated = {k:dict(fit_talks=[t for t,v in folds.items() if v!=k],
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

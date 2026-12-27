import json

import pytest

from stage01 import direct_safety as direct, paired_safety as ps
from stage01.paired_common import publish, sha256
from stage01.native_batches import log_evidence


def test_acp_startup_auth_only():
    warmup = "errorreport.go: You are not logged into Antigravity\n"
    success = "keyringAuth success\nstreamGenerateContent Trace: trace01 ResponseID: response01"
    assert log_evidence(warmup + success) == {"trace": "trace01", "response_id": "response01"}
    for log in (success + "\n" + warmup, "errorreport.go: failure\n" + success, warmup, "mediaresolve\n" + success):
        with pytest.raises(ValueError):
            log_evidence(log)


@pytest.mark.parametrize("valid", [17, 18])
def test_direct_source_binding(tmp_path, monkeypatch, valid):
    keys = [f"A{i:02}" for i in range(1, 22)]
    cases = [dict(case=k, last=1, samples=30000, target="probe", natural_end=True) for k in keys]
    manifest = publish(tmp_path/"A_safety.jsonl", {})
    source = publish(tmp_path/"source.lock.json", dict(manifest=manifest, cases=cases))
    for module in (direct, ps):
        monkeypatch.setattr(module, "SOURCE", source)
        monkeypatch.setattr(module, "MANIFEST", manifest)
    (tmp_path/"ctc.py").write_text("# fixture")
    rec = tmp_path/"ctc.jsonl"
    rec.write_text("".join(json.dumps(dict(case=k, context=["b"], prefixes=[[], ["b"]]))+"\n" for k in keys))
    files = {name: sha256(tmp_path/name) for name in ("ctc.py", "ctc.jsonl")}
    votes = {k: dict(window_ok="yes", endpoint_ok="yes", target_ok="yes", reason="fixture",
                     legal=["no" if i < valid else "unknown", "yes"]) for i, k in enumerate(keys)}
    review = dict(mode=direct.MODE, source=source, manifest=manifest, rule=direct.RULE, blind=False,
                  unseen_evaluated_outputs=True, reviewer="executor", method="fixture", exposure="text",
                  model="fixture", limitations="test only", weights_sha256="a"*64, files=files, cases=votes)
    digest = publish(tmp_path/"source_review.json", review)
    result = direct.adjudicate(tmp_path, dict(cases=cases), digest)
    assert result["valid"] == valid and result["cases"]["A21"]["anchor"] is None
    approval = publish(tmp_path/"approval.json", result)
    if valid == 17:
        with pytest.raises(ValueError, match="insufficient"):
            ps.source_cases(tmp_path, approval)
        return
    assert ps.source_cases(tmp_path, approval)["A18"] == (1, 1)
    result["cases"]["A18"]["anchor"] = 0
    with pytest.raises(ValueError, match="changed"):
        direct.verify(tmp_path, dict(cases=cases), result)
    rec.write_text("changed")
    with pytest.raises(ValueError, match="evidence drift"):
        ps.source_cases(tmp_path, approval)


def test_launch_rejects_drift_and_hold(tmp_path):
    from scripts.paired_job import approved
    sub = tmp_path/"submission"
    sub.mkdir()
    (sub/"HEAD").write_text("b"*40)
    env = publish(sub/"env.sh", {})
    approval = publish(tmp_path/"approval.json", {})
    trajectory = publish(tmp_path/"baseline.turns", {})
    baseline = publish(tmp_path/"baseline.json", dict(approval=approval, trajectory_sha=trajectory))
    limits = dict(CATCHUP_SECONDS=3600, REVIEW_SECONDS=6900, JOB_WALL_SECONDS=64800)
    timing = {k: str(v) for k, v in limits.items()}
    launch = dict(approval=approval, baseline=baseline, code_commit="b"*40, environment_sha256=env,
                  decision="ALLOW_G2_A", reviewer="fixture", steps_per_arm=500,
                  monitor_steps=[64, 128, 250], run_id="c"*64, **limits)
    path = tmp_path/"launch.json"
    for changes in (dict(decision="HOLD"), dict(steps_per_arm=501), dict(code_commit="d"*40),
                    dict(environment_sha256="e"*64), dict(monitor_steps=[64]), dict(JOB_WALL_SECONDS=0)):
        path.write_text(json.dumps(dict(launch, **changes)))
        with pytest.raises(ValueError):
            approved("train", sha256(path), tmp_path, [], timing)
    path.write_text(json.dumps(launch))
    assert approved("train", sha256(path), tmp_path, [], timing) == 64800
    (tmp_path/"baseline.turns").write_text("changed")
    with pytest.raises(ValueError):
        approved("train", sha256(path), tmp_path, [], timing)


def test_lock_report_rejects_rewriting_mechanical_fields(tmp_path, monkeypatch):
    from stage01.safety_report import lock
    from test_paired_safety import panel, reports

    approval = panel(tmp_path, monkeypatch)
    unscored = reports(tmp_path, approval, "base", 0, ps.STEP0)
    (tmp_path/"baseline.json").rename(tmp_path/"baseline.unscored.json")
    path = tmp_path/"baseline.judgments.json"
    rows = {f"A{i:02}": dict(early=False, wrong=False, first_complete=1, reason="fixture")
            for i in range(1, 19)}
    payload = dict(unscored=unscored, reviewer="fixture", method="synthetic", exposure="seen", cases=rows)
    path.write_text(json.dumps(payload))
    rows["A01"]["cap"] = [False]*3
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="override"):
        lock(tmp_path, approval, "base", 0, sha256(path))
    rows["A01"].pop("cap")
    path.write_text(json.dumps(payload))
    totals, digest = lock(tmp_path, approval, "base", 0, sha256(path))
    assert totals["wrong"] == 0 and digest == sha256(tmp_path/"baseline.json")
    with pytest.raises(FileExistsError):
        lock(tmp_path, approval, "base", 0, sha256(path))


def test_monitor_checks_both_arms_and_prior_decisions(tmp_path, monkeypatch):
    from stage01.safety_monitor import arrivals
    from test_paired_safety import launch, checkpoints, decision, PIN

    digest = launch(tmp_path, monkeypatch)
    previous = digest
    for step in ps.MILESTONES:
        checkpoints(tmp_path, step)
        folder = tmp_path/f"gate_{step}"
        folder.mkdir()
        for arm in ps.ARMS:
            publish(folder/f"{arm}.ready", dict(launch=digest, step=step, arm=arm, previous=previous,
                    nonce=PIN, checkpoint=ps.snapshot(tmp_path, arm, step)))
        gate, pins = arrivals(tmp_path, digest, step)
        assert gate.previous == previous and set(pins) == set(ps.ARMS)
        previous = decision(gate, step)
        with pytest.raises(ValueError, match="already published"):
            arrivals(tmp_path, digest, step)
    publish(tmp_path/"ABORT", {})
    with pytest.raises(ValueError, match="live safety"):
        arrivals(tmp_path, digest, 250)

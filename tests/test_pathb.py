"""Path B fixtures. No remote endpoint or real recordings."""
import json
from pathlib import Path
import time

import pytest

from stage01 import agy_bridge as bridge, native_batches as nb
from stage01 import native_intake as ni, native_session as ns


FAKE = r'''#!/usr/bin/env python3
import sys, os, json, pathlib, hashlib, uuid
p = pathlib.Path
assert not list(p.cwd().iterdir())
assert not list(p(sys.argv[sys.argv.index("--gemini-dir")+1]).iterdir())
assert "--include-default-customizations=false" in sys.argv
log = p(sys.argv[sys.argv.index("--log-file")+1])
def send(**kw): print(json.dumps(dict(jsonrpc="2.0", **kw)), flush=True)
for blob in sys.stdin.buffer:
    msg = json.loads(blob)
    i = msg["id"]
    if i == 1:
        send(id=i,result=dict(protocolVersion=1,agentCapabilities=dict(promptCapabilities=dict(audio=True))))
    if i == 2:
        send(id=i,result=dict(sessionId="sid",models=dict(currentModelId="fixture-engine")))
    if i == 3:
        mode = os.environ.get("SIM_FAILURE")
        log.write_text("keyringAuth success\nstreamGenerateContent Trace: xyz123 ResponseID: "+uuid.uuid4().hex+(" mediaresolve" if mode=="log" else ""))
        (log.parent/"observed").write_text(str(len(blob)))
        if mode=="empty":
            send(id=i,result=dict(stopReason="end_turn"))
            continue
        task = json.loads(msg["params"]["prompt"][1]["text"])
        answers = [dict(uid=r["uid"], **{k:"unknown" for k in task["fields"]}) for r in task["rows"]]
        update = dict(sessionUpdate="tool_call" if mode=="tool" else "agent_message_chunk",
                      content=dict(type="text",text=json.dumps(answers)))
        send(method="session/update",params=dict(sessionId="sid", update=update))
        send(id=i,result=dict(stopReason="end_turn",usage=dict(inputTokens=2,outputTokens=0 if mode=="zero" else 3)))
'''


def fixture(p):
    items = [dict(uid="x", audio="x.wav")]
    task = dict(rows=items, kind="listen", fields={"word": []})
    files = {"x.wav": b"RIFF"+bytes(500)}
    spec, raw = next(nb.split(task, files))
    d = dict(model="fixture-engine", model_version="v2", issue_nonce="1"*64, process_id="p")
    spec = nb.binding(d, 1, spec, 0)
    ns.seal(p/"binding.json", ns.encode(spec))
    ns.seal(p/"request.json", raw)
    (p/"attempts").mkdir()
    exe = p/"fake"
    exe.write_text(FAKE)
    exe.chmod(0o700)
    return task, files, d, spec, exe


@pytest.mark.parametrize("error", ["none", "log", "empty", "zero", "tool"])
def test_acp_pipe(tmp_path, monkeypatch, error):
    monkeypatch.setenv("SIM_FAILURE", error)
    task, files, d, spec, exe = fixture(tmp_path)
    if error != "none":
        with pytest.raises(ValueError):
            bridge.submit(tmp_path, tmp_path/"attempts", str(exe), 10)
        assert not (tmp_path/"submit.json").exists()
        return
    call = bridge.submit(tmp_path, tmp_path/"attempts", str(exe), 10)
    r = ns.decode((tmp_path/"submit.json").read_bytes())
    nb.validate_batch(d, spec, r["receipt"], r["answer"].encode(), set())
    assert r["receipt"]["transport_bytes"] == int((tmp_path/"attempts"/call/"observed").read_text())
    for k, v in (("usage", {}), ("log", "errorreport.go"), ("scanned", False), ("ids", {})):
        with pytest.raises(ValueError):
            nb.validate_batch(d, spec, dict(r["receipt"], acp=dict(r["receipt"]["acp"], **{k:v})),
                              r["answer"].encode(), set())


@pytest.mark.parametrize("bad", ["shift", "empty", "repeat", "missing", "reorder", "object", "range"])
def test_merge_never_accepts_cross_batch_rows(bad, monkeypatch):
    task = dict(kind="listen", fields=dict(word=[]), rows=[dict(uid=str(i)) for i in range(21)])
    specs = [dict(start=i, end=i+7, request_sha256="b"*64, request_bytes=400, empty_session_bytes=500)
             for i in (0, 7, 14)]
    stage = dict(task=task, batches=specs)
    monkeypatch.setattr(ni, "validate_batch", lambda *args: None)
    all_rows = [dict(r, word="heard") for r in task["rows"]]
    groups = [all_rows[i:i+7] for i in (0, 7, 14)]
    d = dict(model="unit", model_version="v1", issue_nonce="a"*64, process_id="unit")
    def collect():
        return ni.merge_batches(stage, [dict(answer=json.dumps(g), receipt={}) for g in groups], d, 28, set())
    assert collect() == all_rows
    if bad == "shift":
        groups = [all_rows, [], []]
    if bad == "empty":
        groups[2] = []
    if bad == "repeat":
        groups[1][0] = groups[0][0]
    if bad == "missing":
        groups[2].pop()
    if bad == "reorder":
        groups[1].reverse()
    if bad == "object":
        groups[1] = {}
    if bad == "range":
        specs[1]["start"] = 6
    with pytest.raises(ValueError):
        collect()


def test_deadline_and_future(tmp_path):
    with pytest.raises(TimeoutError):
        ns.wait_file(tmp_path/"none", time.sleep, time.monotonic()-1)
    with pytest.raises(ValueError, match="Future"):
        ns.receive_peer(dict(utc="2200-01-01T00:00:00.000000+00:00"), ns.timestamp(ns.instant()))
    for name in ("mock", "Dummy", "TEST-1", "simulator", "test"):
        assert nb.reserved(name)


def test_current_invalid_can_be_repaired(tmp_path):
    task, files, d, spec, exe = fixture(tmp_path)
    folder = tmp_path/"stage"
    folder.mkdir()
    current = folder/"batch-00"
    def deliver(_):
        if not list(current.glob("rejected-*")):
            ns.send(current, "submit.json", b"[]")
        else:
            bridge.submit(current, tmp_path/"attempts", str(exe), 10)
    raw, _ = ns.collect_batches(task, files, folder, d, 1, set(), deliver, time.monotonic()+15)
    assert ns.decode(raw)[0]["uid"] == "x"
    assert len(list(current.glob("*.reason"))) == 1


def test_supervisor_sigterm(tmp_path):
    import signal
    import sys
    import subprocess
    package = tmp_path/"client"
    package.mkdir()
    (package/"native_session.py").write_text("import time\ntime.sleep(90)\n")
    logs = tmp_path/"logs"
    proc = subprocess.Popen([sys.executable, "-B", "-m", "stage01.native_drill", "supervise",
                             str(package), str(tmp_path/"work"), str(tmp_path/"relay"), "d", str(logs)])
    end = time.monotonic()+10
    while not (logs/"started.json").exists():
        assert time.monotonic() < end and proc.poll() is None
        time.sleep(.02)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=15) != 0
    assert ns.decode((logs/"exit.json").read_bytes())["exit_code"] != 0


def test_reissue_requires_old_audit_and_real_rehearsal(tmp_path, monkeypatch):
    from stage01.native_audit import HEADS, CUSTODY
    old, drill, approval = [tmp_path/p for p in ("old", "drill", "auth")]
    old.write_bytes(ns.encode(dict(status="VERIFIED_REVOKED", heads=HEADS, count=18, custody=CUSTODY)))
    seen = []
    monkeypatch.setattr(ni, "load_panel", lambda *a: seen.append("authorized"))
    monkeypatch.setattr(ni, "_issue", lambda *a, **k: "ok")
    for passed in (False, True):
        drill.write_bytes(ns.encode(dict(simulated=True, platform_path_b=passed, stages=29,
                                         complete_lanes=2, rule=nb.RULE)))
        approval.write_bytes(ns.encode(dict(action="REISSUE_STATELESS_NATIVE_V2", reviewed=True,
            custodian="unit", source=ni.SOURCE, rule=nb.RULE, archive_sha256=ns.digest(old.read_bytes()),
            drill_sha256=ns.digest(drill.read_bytes()), platform_pass=True)))
        args = (None, None, None, approval, ns.digest(approval.read_bytes()), old, drill)
        if not passed:
            with pytest.raises(ValueError):
                ni.controlled_issue(*args)
            assert not seen
        else:
            assert ni.controlled_issue(*args) == "ok" and seen == ["authorized"]

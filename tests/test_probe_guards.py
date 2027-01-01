"""Path B increment only. No cluster calls or real training."""
import json
import os
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import paired_job
from stage01 import paired_probe as probe, paired_common as common, paired_runtime as rt
from stage01 import train_sft_v2 as train
from test_paired_consensus import MinGroup, Store


@pytest.mark.parametrize("kind", probe.SCENARIOS)
def test_injection_limits(kind):
    lo = 615 if kind == "none" else 1
    for v in (lo, 7000):
        assert probe.duration(kind, v) == v
    for v in (lo-1, 7001, 1.0, False, None):
        with pytest.raises(ValueError):
            probe.duration(kind, v)


@pytest.mark.parametrize("kind", probe.SCENARIOS)
def test_exact_injection(monkeypatch, tmp_path, kind):
    args = SimpleNamespace(arm="fixed0", root=tmp_path, inject=kind, seconds=6900 if kind == "none" else 30)
    state = dict(injected=None, polls=[])
    seconds = [args.seconds-1]
    monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=lambda: seconds[0], time=lambda: seconds[0],
                                                       sleep=lambda n: seconds.__setitem__(0, seconds[0]+n)))
    assert not probe.poll(args, 3, state, 0)
    seconds[0] += 1
    if kind == "hard_exit":
        def fake_exit(code):
            raise SystemExit(code)
        monkeypatch.setattr(probe.os, "_exit", fake_exit)
        with pytest.raises(SystemExit):
            probe.poll(args, 3, state, 0)
        assert not (tmp_path/"ABORT").exists() and (tmp_path/"fixed0.3.probe").exists()
    elif kind == "rank":
        with pytest.raises(RuntimeError):
            probe.poll(args, 3, state, 0)
    elif kind == "abort":
        assert not probe.poll(args, 3, state, 0) and (tmp_path/"ABORT").exists()
    elif kind == "slow":
        assert probe.poll(args, 3, state, 0) and state["delay_complete"] == 75
    else:
        assert probe.poll(args, 3, state, 0) and state["injected"] is None
    if kind != "none":
        assert state["injected"] == 30


@pytest.mark.parametrize("step", [2, 64, 128, 250, 500])
def test_durable_before_peer_read(step, tmp_path, monkeypatch):
    synchronized = []
    real = os.fsync

    def fsync(fd):
        real(fd)
        synchronized.append(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    def worker(i):
        path = tmp_path/f"rank_{i}"
        with path.open("x") as f:
            train._write_entry(f, dict(step=step, learning_rate=.01), True, "cpu")
            assert f.fileno() in synchronized
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(worker, range(16)))
    assert len(synchronized) == 16
    assert all(json.loads(f.read_text())["step"] == step for f in tmp_path.iterdir())


@pytest.mark.parametrize("fault", [True, False])
def test_ddp_sync_prevote_and_no_wrapper(tmp_path, fault):
    groups = {arm: MinGroup() for arm in common.ARMS}
    backward = []

    def worker(i):
        arm, rank = common.ARMS[i//8], i % 8
        gate = SimpleNamespace(root=tmp_path, arm=arm, rank=rank, launch="1"*64)
        runtime = rt.Residency(gate, Store(), "cpu")
        runtime.reduce = groups[arm]
        def check(**kw):
            if fault and i == 3:
                raise ValueError("one preflight failed")
        runtime.check = check
        runtime.guard = lambda: None
        class Loss:
            def __truediv__(self, _):
                return self
            def backward(self):
                backward.append(i)
        try:
            train._backward(Loss(), runtime, True)
        except RuntimeError:
            return False
        return True

    with ThreadPoolExecutor(16) as pool:
        status = list(pool.map(worker, range(16)))
    assert status[:8] == [not fault]*8 and status[8:] == [True]*8
    assert sorted(backward) == list(range(8 if fault else 0, 16))


@pytest.mark.parametrize("cause", ["sigterm", "init"])
def test_failed_rank_writes_exit_and_abort(tmp_path, cause):
    with pytest.raises((SystemExit, ValueError)):
        with common.supervised(tmp_path, "fixed0.3", lambda: dict(mode="train")):
            if cause == "sigterm":
                signal.raise_signal(signal.SIGTERM)
            raise ValueError("init failure")
    assert (tmp_path/"ABORT").exists()
    assert json.loads((tmp_path/"fixed0.3.exit").read_text())["exit_code"] != 0


def test_catalog_and_lifecycle(tmp_path):
    catalog = json.loads(Path("scripts/probe_ids.json").read_bytes())
    assert len({c["PROBE_ID"] for c in catalog}) == 5
    for c in catalog:
        env = dict(NPU_RESOURCE="example.org/npu", IMAGE="image", PARTITION="q",
                   **{k: str(v) for k, v in c.items()})
        wall = paired_job.approved("probe", c["PROBE_ID"], tmp_path, catalog, env)
        if c["INJECT"] != "none":
            assert c["SECONDS_TO_TEST"] == 30
        job = paired_job.render(tmp_path, c["PROBE_ID"], "probe", wall, tmp_path, dict(containers=[{}]), env)
        spec = job["spec"]
        task = spec["tasks"][0]
        pod = task["template"]["spec"]
        assert pod["restartPolicy"] == "Never" and spec["maxRetry"] == task["maxRetry"] == 0
        assert pod["activeDeadlineSeconds"] == wall and task["replicas"] == 2
        assert all(p["action"] == "TerminateJob" for p in spec["policies"])
        with pytest.raises(ValueError):
            paired_job.approved("probe", c["PROBE_ID"], tmp_path, catalog, dict(env, SECONDS_TO_TEST=""))
    assert common.wait_limits(dict(CATCHUP_SECONDS=90, REVIEW_SECONDS=120)) == (90, 120)
    with pytest.raises(ValueError):
        common.wait_limits(dict(CATCHUP_SECONDS=False, REVIEW_SECONDS=120))


def test_summary_failure_stops_before_success(tmp_path):
    group = MinGroup()
    def worker(rank):
        gate = SimpleNamespace(root=tmp_path, arm="fixed0", rank=rank, launch="1"*64)
        runtime = rt.Residency(gate, Store(), "cpu")
        runtime.reduce = group
        runtime.check = lambda **kw: None
        def fail():
            if rank == 0:
                raise OSError("summary fsync")
        with pytest.raises(RuntimeError):
            runtime.phase(fail)
            runtime.finish(lambda: rt.EXPECTED)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(worker, range(8)))
    assert not list(tmp_path.glob("*.success")) and (tmp_path/"ABORT").exists()

"""Two CPU groups of eight threads with blocking MIN and shared, durable gate files."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from stage01 import paired_runtime as rt
from stage01 import paired_safety as ps
from test_paired_safety import launch, checkpoints, decision


class MinGroup:
    def __init__(self):
        self.rows = []
        self.ready = threading.Barrier(8, action=self.result, timeout=12)
        self.leave = threading.Barrier(8, timeout=12)

    def result(self):
        self.value = list(map(min, zip(*self.rows, strict=True)))
        self.rows.clear()

    def __call__(self, value):
        self.rows.append(value)
        self.ready.wait()
        result = self.value
        self.leave.wait()
        return result


class Store:
    def set(self, *args):
        pass


@pytest.mark.parametrize("mode", ["pass", "late", "rank", "stale", "terminal", "abort", "postcheck"])
def test_two_live_arms(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(rt, "POLL_SECONDS", .002)
    identity = threading.local()
    monkeypatch.setattr(rt.socket, "gethostname", lambda: getattr(identity, "arm", "sim"))
    sha = launch(tmp_path, monkeypatch)
    checkpoints(tmp_path, 64)
    gates = [ps.PairedGate(tmp_path, sha, a, tmp_path/a, r) for a in ps.ARMS for r in range(8)]
    groups = {a: MinGroup() for a in ps.ARMS}
    for gate in gates:
        runtime = rt.Residency(gate, Store(), "cpu")
        gate.runtime = runtime
        runtime.reduce = groups[gate.arm]
        gate.verify_prefix = lambda _: True
    if mode == "stale":
        for r in range(8):
            ps.publish(tmp_path/f"fixed0.{r}.live", dict(arm="fixed0", rank=r, launch=sha,
                       host="fixed0", nonce=f"{r:064x}"))
        gates = gates[8:]
    victim = gates[0]
    original = victim.verify
    calls = []

    def delayed(step):
        digest = original(step)
        calls.append(step)
        if mode == "late":
            victim.runtime.limit = time.monotonic()-1
        if mode == "postcheck" and len(calls) == 2:
            raise OSError("injected final read failure")
        return digest

    victim.verify = delayed

    def worker(g):
        identity.arm = g.arm
        runtime = g.runtime
        if mode == "stale":
            runtime.begin_wait = lambda: setattr(runtime, "limit", time.monotonic()+.5)
        try:
            runtime.start()
            if mode == "abort" and g is victim:
                ps.publish(tmp_path/"ABORT", dict(reason="test"))

            def load():
                if mode == "rank" and g is victim:
                    raise OSError("injected microbatch error")
            runtime.phase(load)
            if mode not in ("rank", "abort", "stale"):
                g.wait(64)

            def finish():
                if mode == "terminal" and g is victim:
                    raise ValueError("order drift")
                return rt.EXPECTED
            runtime.finish(finish)
            return "finished"
        except RuntimeError as err:
            assert "Paired phase failed" in str(err)
            return "stopped"

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(worker, g) for g in gates]
        if mode not in ("rank", "abort", "stale"):
            limit = time.monotonic()+12
            while not all((tmp_path/"gate_64"/(a+".ready")).is_file() for a in ps.ARMS):
                assert time.monotonic() < limit
                time.sleep(.005)
            decision(gates[0], 64)
        results = [f.result(timeout=15) for f in futures]
    assert set(results) == ({"finished"} if mode == "pass" else {"stopped"})
    if mode == "late":
        assert not list((tmp_path/"gate_64").glob("fixed0.*.ack"))
    if mode in ("late", "postcheck"):
        assert all(g.index == 0 for g in gates)
    if mode != "pass":
        assert (tmp_path/"ABORT").exists() and not list(tmp_path.glob("*.success"))


@pytest.mark.parametrize("mutation", ["count", "bool", "text", "eos", "id"])
def test_strict_tags(mutation):
    row = dict(stop_reason="eos", raw_draft_tokens=0, model_emitted_eos=True, accepted_text="", accepted_ids=[])
    if mutation == "count":
        row.pop("raw_draft_tokens")
    if mutation == "bool":
        row["raw_draft_tokens"] = False
    if mutation == "text":
        row["accepted_text"] = " "
    if mutation == "eos":
        row.pop("model_emitted_eos")
    if mutation == "id":
        row.update(accepted_ids=[True], raw_draft_tokens=1)
    with pytest.raises(ValueError):
        ps.exhausted(row, True)


def test_quota_and_pcm_checked_on_load():
    p = dict(fixed=18, turns=[dict(final=False, retain=18)], pcm_sha256="hash")
    args = (0, {"id": "test"}, (0, "test"), p)
    assert rt.verify_visit(*args, "hash", "fixed18")["fixed"] == 18
    with pytest.raises(ValueError):
        rt.verify_visit(*args, "bad", "fixed18")
    with pytest.raises(ValueError):
        rt.verify_visit(*args, "hash", "fixed0")

def test_reconcile_complete_two_epoch_ledger(tmp_path, monkeypatch):
    import hashlib
    import json
    from itertools import islice
    from stage01.train_sft_v2 import _order, _lr

    rows = [{"id": str(i)} for i in range(8000)]
    plans = {x["id"]: dict(pcm_sha256="a"*64) for x in rows}
    expected = hashlib.sha256()
    for arm in ps.ARMS:
        (tmp_path/arm).mkdir()
        for rank in range(8):
            with (tmp_path/arm/f"rank_{rank}.jsonl").open("x") as stream:
                for j, (epoch, row) in enumerate(islice(_order(rows, rank), 2000)):
                    step = j//4+1
                    rate = _lr(step, 500)
                    uid = row["id"]
                    entry = dict(id=uid, step=step, epoch=epoch, microbatch=j+1, fixed=int(arm[5:]),
                                 pcm_sha256="a"*64, learning_rate=rate, no_frozen_grad_or_update=True)
                    print(json.dumps(entry), file=stream)
                    if arm == ps.ARMS[0]:
                        expected.update(json.dumps([rank, j, epoch, uid, rate, "a"*64]).encode())
    monkeypatch.setattr(rt, "EXPECTED", expected.hexdigest())
    assert rt.reconcile_order(tmp_path, rows, plans, _order, _lr) == expected.hexdigest()
    f = tmp_path/"fixed18/rank_7.jsonl"
    f.write_text(f.read_text().replace('"fixed": 18', '"fixed": 0', 1))
    with pytest.raises(ValueError, match="quota"):
        rt.reconcile_order(tmp_path, rows, plans, _order, _lr)

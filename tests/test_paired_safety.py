"""Synthetic filesystem and CPU checks only. No actual optimizer updates or inference."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time

import pytest
import torch

from stage01 import paired_safety as ps
from stage01 import train_sft_v2 as train

KEYS = [f"A{i:02}" for i in range(1, 22)]
PIN = "a"*64


def panel(root, monkeypatch, valid=18):
    manifest = root/"A_safety.jsonl"
    manifest.write_text("".join(json.dumps(dict(id=k, samples=46080))+"\n" for k in KEYS))
    monkeypatch.setattr(ps, "MANIFEST", ps.sha256(manifest))
    cases = [dict(case=k, samples=46080, last=2, natural_end=True, target="synthetic") for k in KEYS]
    source = ps.publish(root/"source.lock.json", dict(manifest=ps.MANIFEST, cases=cases))
    monkeypatch.setattr(ps, "SOURCE", source)
    votes = {k: dict(window_ok=True, endpoint_ok=True, target_ok=True, anchor=0, legal=["yes"]*3) for k in KEYS}
    listeners = [ps.publish(root/f"listener_{i}.json", dict(source=source, listener=str(i), mode=ps.MODE,
                    chain=str(i)*64, direct_audio_input=True, kind="fresh_isolated_multimodal_process",
                    model="synthetic", model_version="v1", process_id=f"proc-{i}", issue_nonce=str(i)*64, independent=True, unseen_full_text=True,
                    unseen_outputs=True, cases=votes)) for i in range(2)]
    rows = {k: dict(status="valid", anchor=0) if i < valid else dict(status="unknown", reason="cut")
            for i, k in enumerate(KEYS)}
    return ps.publish(root/"approval.json", dict(blind=True, rule=ps.RULE, source=source, listeners=listeners, cases=rows))


def reports(folder, approval, arm, step, ck, early=0):
    name = "baseline" if not step else arm
    turns = folder/(name+".turns")
    with turns.open("x") as stream:
        for key in KEYS:
            for t in range(3):
                print(json.dumps(dict(utt_id=key, turn_idx=t, policy="fixed_holdback", sampling_temperature=0,
                      is_final_turn=t == 2, end_of_speech_prompt=t == 2, end_sample=(t+1)*15360,
                      R_frames=18 if t < 2 else 0, actual_resubmitted_old_frames=18 if t else 0,
                      external_rule_truncated=False, raw_draft_ids=[1], accepted_ids=[1], stop_reason="eos", raw_draft_tokens=1, model_emitted_eos=True,
                      accepted_text="x")), file=stream)
    cases = {k: dict(body=[True]*3, cap=[False]*3, first_complete=1, early=i < early,
                     natural_end=True, wrong=False) for i, k in enumerate(KEYS)}
    identity = {}
    if arm != "base":
        observed = ps.monitor_identity(folder.parent, arm, step, ck)
        identity = dict(monitor_before=observed, monitor_after=observed)
    return ps.publish(folder/(name+".json"), dict(**identity, arm=arm, step=step, checkpoint=ck, policy=ps.POLICY,
                      manifest=ps.MANIFEST, approval=approval, trajectory_sha=ps.sha256(turns), cases=cases))


def launch(root, monkeypatch):
    monkeypatch.setattr(ps, "audit", lambda *_: None)
    approval = panel(root, monkeypatch)
    baseline = reports(root, approval, "base", 0, ps.STEP0)
    return ps.publish(root/"launch.json", dict(run_id=PIN, CATCHUP_SECONDS=7200, REVIEW_SECONDS=7200, approval=approval, baseline=baseline,
                      decision="ALLOW_G2_A", reviewer="synthetic"))


def checkpoints(root, step):
    for arm in ps.ARMS:
        path = root/arm/f"step_{step}"
        (path/"lora").mkdir(parents=True)
        for file in ps.FILES:
            if file.endswith(".safetensors"):
                from safetensors.torch import save_file
                save_file({"weight": torch.tensor([step])}, path/file)
            else:
                (path/file).write_text(arm+str(step))
        ps.publish(path/"checkpoint.json", dict(optimizer_step=step, train_manifest_sha256=ps.CONTROL,
                   files_sha256={f: ps.sha256(path/f) for f in ps.FILES}))


def decision(gate, step, *, mode="ok"):
    folder = gate.root/f"gate_{step}"
    ready = gate._arrivals(step, folder)
    scores = {a: reports(folder, gate.approval, a, step, ps.snapshot(gate.root, a, step),
                         4 if mode == "limit" and a == "fixed18" else 0) for a in ps.ARMS}
    if mode == "missing":
        scores.pop("fixed18")
    if mode == "null_pin":
        scores["fixed18"] = None
    if mode == "tamper":
        (folder/"fixed0.turns").write_bytes(b"altered")
    return ps.publish(folder/"decision.json", dict(launch=gate.launch, baseline=gate.base_sha,
                      previous=gate.previous, decision="HOLD" if mode == "hold" else "PASS",
                      reviewer="mock", step=128 if mode == "stale" else step, scores=scores, ready=ready))


def test_in_process_two_arms_all_ranks_and_three_stops(tmp_path, monkeypatch):
    launch_sha = launch(tmp_path, monkeypatch)
    gates = [ps.PairedGate(tmp_path, launch_sha, a, tmp_path/a, r) for a in ps.ARMS for r in range(8)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for step in (64, 128, 250):
            checkpoints(tmp_path, step)
            folder = tmp_path/f"gate_{step}"
            deadline = time.monotonic()+15

            def pause(_):
                if time.monotonic() > deadline:
                    raise TimeoutError("Rendezvous deadline")
                time.sleep(.005)

            futures = [pool.submit(g.wait, step, pause) for g in gates[:-1]]
            while not all((folder/(arm+".ready")).exists() for arm in ps.ARMS):
                pause(0)
            assert all(not f.done() for f in futures)
            expected = decision(gates[0], step)
            while not (folder/"fixed0.0.ack").exists():
                pause(0)
            assert all(not f.done() for f in futures)
            futures.append(pool.submit(gates[-1].wait, step, pause))
            assert {f.result(timeout=16) for f in futures} == {expected}
            assert all(g.previous == expected for g in gates)


def blocked(_):
    raise TimeoutError("Still waiting")


@pytest.mark.parametrize("mode", ["hold", "limit", "missing", "stale", "tamper", "checkpoint", "null_pin"])
def test_gate_fail_closed(tmp_path, monkeypatch, mode):
    launch_sha = launch(tmp_path, monkeypatch)
    checkpoints(tmp_path, 64)
    gates = [ps.PairedGate(tmp_path, launch_sha, a, tmp_path/a, 0) for a in ps.ARMS]
    for g in gates:
        with pytest.raises(TimeoutError):
            g.wait(64, blocked)
        assert not list((tmp_path/"gate_64").glob("*.ack"))
    decision(gates[0], 64, mode=mode)
    if mode == "checkpoint":
        (tmp_path/"fixed0/step_64"/ps.FILES[0]).write_bytes(b"changed")
    for g in gates:
        with pytest.raises((ValueError, RuntimeError)):
            g.verify(64)
        assert g.index == 0


def test_source_minimum_and_duplicate_json(tmp_path, monkeypatch):
    approval = panel(tmp_path, monkeypatch, 17)
    with pytest.raises(ValueError, match="18"):
        ps.source_cases(tmp_path, approval)
    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"key":1,"key":2}', object_pairs_hook=ps.unique)
    with pytest.raises(FileExistsError):
        ps.publish(tmp_path/"approval.json", {})


@pytest.mark.parametrize("metric", (*ps.METRICS, "capped"))
def test_inclusive_thresholds_and_both_comparators(metric):
    zero = dict.fromkeys((*ps.METRICS, "capped"), 0)
    n = 2 if metric in ("capped", "empty") else 4
    limit = dict(zero, **{metric: n})
    below = dict(zero, **{metric: n-1})
    assert not ps.stop_reasons(zero, below, below)
    assert ps.stop_reasons(zero, limit, below)
    assert ps.stop_reasons(zero, below, limit)
    assert ps.stop_reasons(limit, zero, limit)


def test_paired_event_denominators(tmp_path, monkeypatch):
    approval = panel(tmp_path, monkeypatch)
    cases = ps.source_cases(tmp_path, approval)
    reports(tmp_path, approval, "base", 0, ps.STEP0)
    x, _ = ps.read(tmp_path/"baseline.json")
    x["cases"]["A01"].update(first_complete=2, body=[False, False, True])
    x["cases"]["A02"].update(first_complete=None, body=[False]*3, wrong=True)
    x["cases"]["A21"].update(early=True, cap=[True]*3)
    result = ps.score(x, cases, approval, "base", 0, ps.STEP0)
    assert result == dict(empty=1, capped=1, early=0, wrong=1, final_only=1, stall=2)
    x["cases"]["A01"]["body"][2] = False
    with pytest.raises(ValueError):
        ps.score(x, cases, approval, "base", 0, ps.STEP0)


@pytest.mark.parametrize("mode", ["grad", "change", "replace", "unfreeze"])
def test_frozen_parameters(mode):
    p = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    named, frozen = {"p": p}, {"p": (p, p._version)}
    train._check_frozen(named, frozen)
    if mode == "grad":
        p.grad = torch.zeros_like(p)
    if mode == "change":
        p.add_(1)
    if mode == "replace":
        named["p"] = p.clone()
    if mode == "unfreeze":
        p.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Frozen"):
        train._check_frozen(named, frozen)


@pytest.mark.parametrize("mode", ["persistent_zero_gradient", "persistent_no_change", "peer", "single"])
def test_durable_before_collective_stop(tmp_path, monkeypatch, mode):
    path = tmp_path/"ledger"
    group = dict(total=2, nonzero=1, changed=1, persistent_zero_gradient=False, persistent_no_change=False)
    groups = {g: group.copy() for g in ("lora_A", "lora_B", "adapter")}
    if mode.startswith("persistent"):
        groups["lora_A"][mode] = True
    entry = dict(step=2, gradient_groups=groups)
    order = []
    fsync = os.fsync

    def sync(fd):
        fsync(fd)
        order.append("durable")

    def collective(flag, op):
        assert order == ["durable"] and json.loads(path.read_text()) == entry
        order.append("reduced")
        if mode == "peer":
            flag.fill_(1)

    monkeypatch.setattr(train.os, "fsync", sync)
    monkeypatch.setattr(torch.distributed, "all_reduce", collective)
    with path.open("x") as ledger:
        if mode == "single":
            train._write_entry(ledger, entry, True, "cpu")
        else:
            with pytest.raises(RuntimeError, match="GRADIENT_GROUP_REVIEW"):
                train._write_entry(ledger, entry, True, "cpu")
    assert order == ["durable", "reduced"]


@pytest.mark.parametrize("arm,fault,end", [
    ("fixed0", "gradient", 2), ("fixed18", "mutation", 3),
    ("fixed0", "wait", 64), ("fixed18", "wait", 250),
])
def test_production_loop_cannot_cross_stop(tmp_path, monkeypatch, arm, fault, end):
    """Drive the production loop with a counter in place of AdamW, no training."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from stage01 import paired_preflight as pf, retain_schedule

    calls = []
    saved = []
    checked = []
    frozen = torch.nn.Parameter(torch.ones(1), requires_grad=False)

    class Counter:
        param_groups = [dict(weight_decay=.01)]

        def zero_grad(self, **kw):
            pass

        def step(self):
            calls.append(self.param_groups[0]["lr"])
            if fault == "mutation" and len(calls) == end:
                frozen.add_(1)

    class Fake:
        require_backward_grad_sync = True
        no_sync = staticmethod(nullcontext)

        def __call__(self, *args):
            return Loss()

    class Loss:
        def detach(self):
            return 1.

        def __truediv__(self, _):
            return self

        def backward(self):
            pass

    class Gate:
        def wait(self, step):
            assert saved[-1] == len(calls) == step
            checked.append(step)
            if step == end:
                raise RuntimeError("waiting")

    def diagnostics(*args):
        return {k: dict(persistent_zero_gradient=False,
                        persistent_no_change=fault == "gradient" and k == "lora_B" and len(calls) == 2)
                for k in ("adapter", "lora_A", "lora_B")}

    model = SimpleNamespace(named_parameters=lambda: [("frozen", frozen)])
    monkeypatch.setattr(train, "WhisperQwenSTModel", SimpleNamespace(from_simulsense_dir=lambda **kw: model))
    monkeypatch.setattr(train, "paired_trainer", lambda *_: model)
    monkeypatch.setattr(train, "DistributedDataParallel", lambda *a, **kw: Fake())
    monkeypatch.setattr(train, "_order", lambda *_: iter([(0, {"id": "test", "natural_end": True})]*2000))
    monkeypatch.setattr(train, "_audio", lambda *_: ([], []))
    monkeypatch.setattr(train, "sha256", lambda _: pf.PLANS[arm])
    monkeypatch.setattr(train, "inspect_gradients", lambda _, detailed: {} if detailed else None)
    monkeypatch.setattr(train, "changes", diagnostics)
    monkeypatch.setattr(train, "save_joint_sft_checkpoint", lambda *a, **kw: saved.append(kw["step"]))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(max_memory_allocated=lambda: 0), raising=False)
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **kw: Counter())
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **kw: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    from stage01 import paired_runtime
    monkeypatch.setattr(paired_runtime, "Residency", lambda *_: SimpleNamespace(start=lambda: None,
                                                                                phase=lambda fn: fn()))
    monkeypatch.setattr(paired_runtime, "expected_visits", lambda *_: iter([(0, "test")]*2000))
    monkeypatch.setattr("stage01.retain_sft.audio_digest", lambda _: "pcm")
    monkeypatch.setattr(ps, "PairedGate", lambda *_: Gate())
    monkeypatch.setattr(retain_schedule, "load_plans", lambda *a, **kw: {"test": {"policy": "fixed", "fixed": int(arm[5:]), "pcm_sha256": "pcm", "turns": []}})
    args = SimpleNamespace(mode="train", retain_plan=True, retain_plan_mode=arm, output_dir=tmp_path/arm,
                           paired_dir=tmp_path, launch_sha=PIN, paired_store=None)
    reason = {"gradient": "GRADIENT_GROUP_REVIEW", "mutation": "Frozen", "wait": "waiting"}[fault]
    with pytest.raises(RuntimeError, match=reason):
        train._train(args, dict(device="cpu"), [], ps.CONTROL, 0)
    assert calls == [train._lr(i, 500) for i in range(1, end+1)]
    assert checked == saved == [s for s in ps.MILESTONES if s <= end]
    rows = list(map(json.loads, (tmp_path/arm/"rank_0.jsonl").read_text().splitlines()))
    if fault == "gradient":
        assert rows[-1]["halt"] == "GRADIENT_GROUP_REVIEW" and len(rows) == 8
    if fault != "mutation":
        assert all(r["no_frozen_grad_or_update"] for r in rows[3::4])


def test_wrong_batch_cannot_use_an_old_approval(tmp_path, monkeypatch):
    approval = panel(tmp_path, monkeypatch)
    assert sum(a is not None for _, a in ps.source_cases(tmp_path, approval).values()) == 18
    with (tmp_path/"A_safety.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="manifest"):
        ps.source_cases(tmp_path, approval)


@pytest.mark.parametrize("drift", ["eos", "empty", "carry", "terminal", "missing", "extra"])
def test_scored_turns_must_match_log_even_after_rehash(tmp_path, monkeypatch, drift):
    approval = panel(tmp_path, monkeypatch)
    reports(tmp_path, approval, "base", 0, ps.STEP0)
    report, _ = ps.read(tmp_path/"baseline.json")
    path = tmp_path/"baseline.turns"
    rows = list(map(json.loads, path.read_text().splitlines()))
    if drift == "eos":
        rows[0]["stop_reason"] = "max_tokens"
    if drift == "empty":
        rows[0]["accepted_text"] = " "
    if drift == "carry":
        rows[1]["actual_resubmitted_old_frames"] = 0
    if drift == "terminal":
        rows[2]["end_of_speech_prompt"] = False
    if drift == "missing":
        rows = rows[:-1]
    if drift == "extra":
        rows.append(rows[0])
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    report["trajectory_sha"] = ps.sha256(path)
    with pytest.raises(ValueError):
        ps.check_turns(tmp_path, path, report)


@pytest.mark.parametrize("final,reason,n,ok", [
    (True, "end_of_stream", 48, True), (False, "max_tokens", 48, True),
    (True, "eos", 47, True), (False, "eos", 0, True),
    (True, "eos", 48, False), (False, "eos", 48, False),
    (True, "max_tokens", 48, False), (False, "end_of_stream", 48, False),
    (True, "end_of_stream", 47, False), (False, "max_tokens", 47, False),
    (True, "end_of_stream", 49, False), (False, "invalid", 48, False),
])
def test_stop_contract(final, reason, n, ok):
    event = dict(accepted_ids=[1]*n, stop_reason=reason, model_emitted_eos=reason=="eos",
                 raw_draft_tokens=n, accepted_text="x" if n else "")
    if ok:
        assert ps.exhausted(event, final) is (reason != "eos")
    else:
        with pytest.raises(ValueError):
            ps.exhausted(event, final)


def test_natural_exhaustion_counts_each_talk_once(tmp_path, monkeypatch):
    approval = panel(tmp_path, monkeypatch)
    cases = ps.source_cases(tmp_path, approval)
    reports(tmp_path, approval, "base", 0, ps.STEP0)
    x, _ = ps.read(tmp_path/"baseline.json")
    path = tmp_path/"baseline.turns"
    rows = list(map(json.loads, path.read_text().splitlines()))
    base = ps.score(x, cases, approval, "base", 0, ps.STEP0)
    for i, count in [(2, 1), (0, 1), (5, 2)]:
        row = rows[i]
        row.update(stop_reason="end_of_stream" if row["is_final_turn"] else "max_tokens",
                   raw_draft_ids=[3]*48, accepted_ids=[3]*48, model_emitted_eos=False, raw_draft_tokens=48)
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        x["trajectory_sha"] = ps.sha256(path)
        with pytest.raises(ValueError):
            ps.check_turns(tmp_path, path, x)
        x["cases"][row["utt_id"]]["cap"][row["turn_idx"]] = True
        ps.check_turns(tmp_path, path, x)
        totals = ps.score(x, cases, approval, "base", 0, ps.STEP0)
        assert totals["capped"] == count
        assert bool(ps.stop_reasons(base, base, totals)) is (count == 2)


def test_atomic_publish_leaves_no_temporary_link(tmp_path):
    path = tmp_path/"lock"
    ps.publish(path, {"a": 1})
    with pytest.raises(FileExistsError):
        ps.publish(path, {"a": 2})
    assert list(tmp_path.iterdir()) == [path] and path.stat().st_nlink == 1


def test_residency_store_heartbeat_deadline_abort_and_stale_peer(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from stage01 import paired_runtime as rt
    store = {}
    gate = SimpleNamespace(arm="fixed0", root=tmp_path, rank=0, launch=PIN)
    runtime = rt.Residency(gate, SimpleNamespace(set=store.__setitem__), "cpu")
    clock = [1000.]
    monkeypatch.setattr(rt, "time", SimpleNamespace(monotonic=lambda: clock[0], monotonic_ns=lambda: 1,
                                                   sleep=lambda n: clock.__setitem__(0, clock[0]+n)))
    calls = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda flag, op: calls.append(flag.tolist()))
    for p in runtime.paths[1:]:
        arm, r, _ = p.name.split(".")
        ps.publish(p, dict(arm=arm, rank=int(r), host=rt.socket.gethostname() if arm=="fixed0" else "other",
                           launch=PIN))
    ps.publish(runtime.mine, dict(launch=PIN))
    runtime.until(lambda: True)
    assert store["safety/fixed0.0"] == "1" and calls == [[1, 1]]
    runtime.begin_wait()
    runtime.until(lambda: clock[0] > 1000)
    assert calls == [[1, 1], [0, 1], [1, 1]]
    clock[0] += 601
    with pytest.raises(ValueError, match="Stale"):
        runtime.check()
    clock[0] += 7200
    with pytest.raises(ValueError, match="wall-clock"):
        runtime.check()
    runtime.limit = None
    ps.publish(tmp_path/"ABORT", dict(arm="fixed18"))
    with pytest.raises(ValueError, match="abort"):
        runtime.check()


def test_order_drift_rejected_before_hash(tmp_path):
    from stage01.paired_runtime import reconcile_order
    (tmp_path/"fixed0").mkdir()
    (tmp_path/"fixed0/rank_0.jsonl").write_text(json.dumps(dict(id="y", step=1, epoch=0, microbatch=1)))
    with pytest.raises(ValueError, match="Visit order"):
        reconcile_order(tmp_path, [{"id": "x"}], {}, train._order, train._lr)


def test_baseline_requires_approved_source_before_model_access(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from stage01.safety_baseline import run

    approval = panel(tmp_path, monkeypatch, valid=17)
    with pytest.raises(ValueError, match="Fewer than 18"):
        run(SimpleNamespace(root=tmp_path, approval_sha=approval))
    assert not list(tmp_path.glob("baseline*"))


def test_monitor_binds_loaded_groups_and_score(tmp_path, monkeypatch):
    from proposed_modules.joint_sft_checkpoint import PROTOCOL, save_joint_sft_checkpoint
    from stage01.retain_sft import RetainLoRA
    from test_stage01_pipeline_e2e import _build_tiny_backbone

    approval = panel(tmp_path, monkeypatch)
    cases = ps.source_cases(tmp_path, approval)
    reports(tmp_path, approval, "base", 0, ps.STEP0)
    base, _ = ps.read(tmp_path/"baseline.json")
    assert "monitor_before" not in base
    assert ps.score(base, cases, approval, "base", 0, ps.STEP0)["wrong"] == 0

    model = _build_tiny_backbone()
    for key, value in PROTOCOL.items():
        setattr(model, key, value)
    RetainLoRA(model, rank=16, joint_adapter=True)
    model.eval().requires_grad_(False)
    initial = {k: v["sha256"] for k, v in ps._fingerprints(model).items()}
    monkeypatch.setattr(ps, "INITIAL", initial)
    groups = dict(merged_qwen=next(p for n, p in model.llm.named_parameters() if ".lora_" not in n),
                  whisper=next(model.speech_encoder.parameters()),
                  speech_adapter=next(model.speech_adapter.parameters()),
                  new_lora=next(p for n, p in model.llm.named_parameters() if ".lora_" in n))
    # An updated adapter is legitimate only for its own ready checkpoint.
    for key in ("new_lora", "speech_adapter"):
        groups[key].add_(1)
    folder = tmp_path/"gate_64"
    folder.mkdir()
    for arm in ps.ARMS:
        (tmp_path/arm).mkdir()
        save_joint_sft_checkpoint(model, tmp_path/arm/"step_64", step=64, manifest_sha256=ps.CONTROL)
        ck = ps.snapshot(tmp_path, arm, 64)
        ps.publish(folder/f"{arm}.ready", dict(step=64, arm=arm, checkpoint=ck, nonce=PIN))
        observed = ps.monitor_identity(tmp_path, arm, 64, ck, model)
        reports(folder, approval, arm, 64, ck)
        report, _ = ps.read(folder/f"{arm}.json")
        assert observed == report["monitor_before"] == report["monitor_after"]
        def check():
            return ps.score(report, cases, approval, arm, 64, ck, root=tmp_path)
        assert check()["wrong"] == 0
        for name, tensor in groups.items():
            orig = tensor.clone()
            tensor.add_(1)
            with pytest.raises(ValueError, match="Loaded monitor"):
                ps.monitor_identity(tmp_path, arm, 64, ck, model)
            tensor.copy_(orig)
            with monkeypatch.context() as m:
                for phase in ("monitor_before", "monitor_after"):
                    m.setitem(report[phase]["weights"], name, PIN)
                with pytest.raises(ValueError, match="monitor identity"):
                    check()
        for key in ("monitor_before", "monitor_after"):
            with monkeypatch.context() as m:
                m.delitem(report, key)
                with pytest.raises(ValueError, match="monitor identity"):
                    check()
        for key in ("code_sha256", "ready_sha256"):
            with monkeypatch.context() as m:
                m.setitem(report["monitor_after"], key, PIN)
                with pytest.raises(ValueError, match="monitor identity"):
                    check()

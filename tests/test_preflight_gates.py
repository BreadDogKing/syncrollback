"""No optimizer steps. Synthetic drift, order and coverage tests for the preflight."""
from types import SimpleNamespace
import json

import pytest
import torch

from stage01 import release_receipts as rr
from stage01.gradient_audit import changes, inspect_gradients
from stage01.paired_preflight import compare, late_run
from stage01.retain_schedule import load_plans, schedule
from stage01.train_sft_v2 import _layer_counter, _lr


def fixture():
    inputs = dict(dev=[], scores=[], old0=[], old18=[])
    probes = []
    valid_index = 0
    for n in range(1, 33):
        case = f"T{n:02d}"
        valid = n not in (18, 22)
        size = 8 if valid_index < 23 else 7
        if valid:
            valid_index += 1
        inputs["dev"].append(dict(id=case, case=case, samples=size * 15360))
        inputs["scores"].append(dict(case=case, valid=valid))
        for arm in (18, 0):
            for i in range(size):
                inputs[f"old{arm}"].append(dict(case=case, utt_id=case, turn_idx=i, new_start_sample=i*15360,
                    end_sample=(i+1)*15360, is_final_turn=i == size-1, actual_resubmitted_old_frames=arm if i else 0,
                    stop_reason="eos", accepted_ids=[1], raw_draft_ids=[1], first_step_stop_prob=0.125))
                if valid:
                    for route in (arm, 18-arm):
                        probes.append(dict(case=case, history=arm, turn=i, route=route, final=i == size-1,
                                           choice_match=True, p_error=0., current=dict(chosen=1, stop=False, eos=0.125)))
    return inputs, probes


@pytest.mark.parametrize("mode", ["duplicate", "missing", "greedy", "claimed", "prob", "wrong_arm", "input"])
def test_release_requires_exact_coverage(mode):
    inputs, probes = fixture()
    assert rr.validate(inputs, probes)["choice_match"] == 466
    if mode == "duplicate":
        probes[-1] = probes[0]
    if mode == "missing":
        probes = probes[:-1]
    if mode == "greedy":
        probes[0]["current"]["chosen"] = 2
    if mode == "claimed":
        probes[0]["choice_match"] = False
    if mode == "prob":
        probes[0]["current"]["eos"] = float("nan")
    if mode == "wrong_arm":
        probes[0]["route"] = 42
    if mode == "input":
        inputs["old0"][1] = inputs["old0"][0]
    with pytest.raises(ValueError):
        rr.validate(inputs, probes)


def test_release_wrong_pin(tmp_path):
    path = tmp_path / "wrong"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Unpinned"):
        rr.load_inputs(dict(dev=path))


def test_counter_removed_after_failure():
    layer = torch.nn.Identity()
    with pytest.raises(ValueError, match="abort"):
        with _layer_counter(SimpleNamespace(layers=[layer])) as calls:
            layer(torch.ones(1))
            raise ValueError("abort")
    layer(torch.ones(1))
    assert calls == [1] and not layer._forward_pre_hooks


def test_gradient_coverage_and_reason_without_optimization():
    params = {k: torch.nn.Parameter(torch.ones(2)) for k in
              ("foo.lora_A.default.weight", "foo.lora_B.default.weight", "backbone.speech_adapter.weight")}
    with pytest.raises(RuntimeError, match="Disconnected"):
        inspect_gradients(params, True)
    for name, p in params.items():
        p.grad = torch.zeros_like(p) if "lora_A" in name else torch.ones_like(p)
    first = inspect_gradients(params, True)
    a = changes(params, first, 1, _lr(1), 0.01, {})
    assert a["lora_A"]["nonzero"] == 0 and a["lora_B"]["nonzero"] == 1
    assert a["lora_A"]["unchanged"]["zero_gradient_consistent_with_zero_B_decay_below_epsilon"] == 1
    second = inspect_gradients(params, True)
    b = changes(params, second, 2, _lr(2), 0.01, a)
    assert b["lora_A"]["persistent_zero_gradient"] and b["adapter"]["persistent_no_change"]
    assert not b["lora_B"]["persistent_zero_gradient"]
    params["backbone.speech_adapter.weight"].grad[0] = float("inf")
    with pytest.raises(RuntimeError, match="Nonfinite"):
        inspect_gradients(params, False)


def test_late_empty_must_roll_and_resume():
    turns = [dict(turn_index=i, target_text="x") for i in range(21)]
    row = dict(turns=turns)
    plan = dict(turns=schedule([15360*(i+1) for i in range(len(turns))], lambda *_: 18))
    for i in (0, 1, 16, 17, 19, 20):
        turns[i]["target_text"] = ""
    assert late_run(row, plan) == ([], None)
    turns[18]["target_text"] = ""
    turns[19]["target_text"] = "正文"
    assert late_run(row, plan) == ([17, 18], 19)


def test_fixed_zero_mode_and_lr(tmp_path):
    ends = [15360, 30720, 33760]
    rows = [dict(id=i, natural_end=bool(i), turns=[dict(end_sample=t) for t in ends]) for i in range(2)]
    data = [dict(id=i, natural_end=bool(i), turns=schedule(ends, lambda *_: 0), fixed=0,
                 policy="fixed", samples=ends[-1], pcm_sha256="a"*64) for i in range(2)]
    p = tmp_path/"example"
    p.write_text("".join(json.dumps(r)+"\n" for r in data))
    assert len(load_plans(p, rows, mode="verify0")) == 2
    for mode in ("verify18", "fixed0", "fixed18"):
        with pytest.raises(ValueError):
            load_plans(p, rows, mode=mode)
    assert _lr(1, 500) == 6e-7 and _lr(50, 500) == 3e-5 and _lr(500, 500) == 0
    assert _lr(500) > 0


def test_equivalence_checks_all_positions():
    x = torch.tensor([[1., 3.], [1., 2.]])
    result = compare(x, x.clone(), torch.tensor([1, 0]))
    assert result["per_position"] == [0., 0.] and result["flips"] == 0
    with pytest.raises(ValueError):
        compare(x, x[1:], torch.tensor([1, 0]))


def test_physical_transcription_barrier(tmp_path):
    import io
    import wave
    from zipfile import ZipFile
    from stage01.prefix_intake import TRANSCRIPT, prepare, digest, csv_bytes, lock_and_release

    audio = io.BytesIO()
    with wave.open(audio, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(bytes(2*(7680+100)))
    folder = tmp_path / "stage"
    data = dict(case="X", samples=100, pcm_sha=digest(bytes(200)), wav=audio.getvalue(),
                trigger="hidden1", cue="hidden2", target="hidden3")
    h = prepare(folder, [data])
    assert not (folder/"1b.zip").exists()
    with ZipFile(folder/"1a.zip") as z:
        assert set(z.namelist()) == {"P001.wav", "transcribe.csv"}
        assert b"hidden" not in z.read("transcribe.csv")
    returns = []
    for n in ("A", "B"):
        path = tmp_path/n
        path.write_bytes(csv_bytes([TRANSCRIPT, ["P001", "P001.wav", n, "未知", "低，模糊"]]))
        returns.append((n, path, digest(path.read_bytes())))
    declarations = {n: dict(listener=n, packet=digest((folder/"1a.zip").read_bytes()),
                            unseen_full_text=True, unseen_outputs=True, independent=True, direct_audio_input=True,
                            kind="fresh_isolated_multimodal_process", model="synthetic", model_version="v1",
                            process_id="proc-"+n, issue_nonce=n.lower()*64)
                    for n in ("A", "B")}
    for bad in ({}, dict(declarations, A=dict(declarations["A"], unseen_full_text=1)),
                dict(declarations, B=dict(declarations["B"], heard_audio=False))):
        with pytest.raises(ValueError, match="declaration"):
            lock_and_release(folder, h, returns, declarations=bad)
    with pytest.raises(ValueError, match="Two distinct"):
        lock_and_release(folder, h, returns[:1], declarations=declarations)
    with pytest.raises(ValueError, match="Hash"):
        lock_and_release(folder, h, [returns[0], ("B", returns[1][1], "0"*64)], declarations=declarations)
    assert not (folder/"1b.zip").exists()
    lock_and_release(folder, h, returns, declarations=declarations)
    with ZipFile(folder/"1b.zip") as z:
        assert b"hidden3" in z.read("decision.csv")
        assert z.read("transcription_lock.sha256").decode() == digest((folder/"1a.lock.json").read_bytes())
    with pytest.raises(FileExistsError):
        lock_and_release(folder, h, returns, declarations=declarations)


def test_fixed0_uses_shared_trainable_graph(monkeypatch):
    import numpy as np
    from stage01 import paired_preflight as pf
    from stage01.retain_sft import RetainLoRA, audio_digest
    from test_stage01_pipeline_e2e import _build_tiny_backbone

    model = _build_tiny_backbone()
    for key, value in pf.PROTOCOL.items():
        setattr(model, key, value)
    trainer = RetainLoRA(model, rank=16, joint_adapter=True)
    wav = np.linspace(-0.3, 0.3, 32000, dtype=np.float32)
    ends = [15360, 30720, len(wav)]
    turns = list(zip(ends, [[5], [], [7]]))
    row = dict(id="tiny", natural_end=True, turns=[dict(turn_index=i, target_text="") for i in range(3)])
    plan = dict(turns=schedule(ends, lambda *_: 0), pcm_sha256=audio_digest(wav))
    monkeypatch.setattr(pf, "_audio", lambda *_: (wav, turns))
    result = pf.check_sample(model, trainer, row, plan, True)
    assert result["comparison"]["flips"] == 0
    assert result["comparison"]["max_abs"] < 1e-4
    assert len(result["labels"]) == 5
    assert all(p.grad is None for p in trainer.parameters())

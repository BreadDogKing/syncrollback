"""Fixed-plan CLI, real frame accounting, cropped prompts and exact reload."""
import json

import numpy as np
import pytest

from proposed_modules.joint_sft_checkpoint import PROTOCOL, load_joint_sft_checkpoint, save_joint_sft_checkpoint
from stage01.retain_schedule import CHUNK, load_plans, schedule
from stage01.retain_sft import RetainLoRA, audio_digest
from stage01.train_sft_v2 import _require_exact
from stage01.run_stage1_streaming import stream_single_utterance
from stage01.verify_fixed18 import _check_receipts, _fingerprints, _fixed_snapshot
from test_stage01_pipeline_e2e import _build_tiny_backbone


def _examples():
    for natural in (True, False):
        ends = [CHUNK, 2 * CHUNK, 2 * CHUNK + (480 if natural else CHUNK)]
        wav = np.linspace(-.5, .5, ends[-1], dtype=np.float32)
        row = dict(id=str(natural), natural_end=natural, turns=[dict(end_sample=e) for e in ends])
        plan = dict(id=row["id"], policy="fixed", fixed=18, samples=len(wav),
                    pcm_sha256=audio_digest(wav), turns=schedule(ends, lambda *_: 18))
        yield row, plan, wav, list(zip(ends, [[5], [], [7, 8]]))


def test_load_requires_explicit_mode(tmp_path):
    manifest, plans, _, _ = map(list, zip(*_examples()))
    path = tmp_path / "plans.jsonl"

    def write():
        path.write_text("".join(json.dumps(x) + "\n" for x in plans))

    write()
    assert list(load_plans(path, manifest, mode="verify18").values()) == plans
    for mode in ("mixed", "fixed18", "invalid"):
        with pytest.raises(ValueError):
            load_plans(path, manifest, mode=mode)
    with pytest.raises(ValueError):
        load_plans(path, manifest[::-1], mode="verify18")
    plans[1]["fixed"] = 9
    write()
    with pytest.raises(ValueError):
        load_plans(path, manifest, mode="verify18")
    plans[1]["fixed"] = 18
    plans[1]["turns"][-1]["retain"] = 18
    write()
    with pytest.raises(ValueError):
        load_plans(path, manifest, mode="verify18")


def test_default_has_no_external_cut_and_no_retain_fails_verification():
    from test_stage01_pipeline_e2e import _FakeStreamingModel

    _, plan, wav, _ = next(_examples())
    _, audits = stream_single_utterance(
        _FakeStreamingModel(), wav, utt_id="plain", tgt_lang="zh", policy="no_retain", chunk_ms=960)
    assert all(not a["external_rule_truncated"] and a["R_frames"] == 0 for a in audits)
    with pytest.raises(RuntimeError, match="inference drift"):
        _check_receipts(audits, plan["turns"], True)


def test_train_and_reload_fixed18(tmp_path, monkeypatch):
    def fresh():
        model = _build_tiny_backbone()
        for key, value in PROTOCOL.items():
            setattr(model, key, value)
        return model

    model = fresh()
    trainer = RetainLoRA(model, rank=16, joint_adapter=True)
    model.eval()
    checkpoint = tmp_path / "step_0"
    save_joint_sft_checkpoint(model, checkpoint, step=0, manifest_sha256="1" * 64)
    other = fresh()
    load_joint_sft_checkpoint(other, checkpoint)
    assert _fingerprints(other) == _fingerprints(model)
    for row, plan, wav, targets in _examples():
        monkeypatch.setattr("stage01.verify_fixed18._audio", lambda *_: (wav, targets))
        before = _fixed_snapshot(model, trainer, row, plan)
        _require_exact(before, _fixed_snapshot(other, None, row, plan))
        assert before["teacher"]["flips"] == 0
        audits = before["free"]["actions"]
        assert [a["R_frames"] for a in audits] == [18, 18, 0]
        assert [a["actual_resubmitted_old_frames"] for a in audits] == [0, 18, 18]
        assert [a["committed_audio_frames"] for a in audits[:2]] == [30, 48]
        assert audits[-1]["is_final_turn"] is True
        assert audits[-1]["end_of_speech_prompt"] is row["natural_end"]


def test_single_update_then_replay(tmp_path, monkeypatch):
    from stage01.check_fixed18_step import update_once

    model = _build_tiny_backbone()
    other = _build_tiny_backbone()
    for m in (model, other):
        for key, value in PROTOCOL.items():
            setattr(m, key, value)
    trainer = RetainLoRA(model, rank=16, joint_adapter=True)
    data = list(_examples())
    rows = [r for r, _, _, _ in data]
    plans = {r["id"]: p for r, p, _, _ in data}
    audio = {r["id"]: (w, t) for r, _, w, t in data}

    def read(row, _model):
        return audio[row["id"]]

    monkeypatch.setattr("stage01.check_fixed18_step._audio", read)
    monkeypatch.setattr("stage01.verify_fixed18._audio", read)
    stats = update_once(trainer, rows, plans, _fingerprints(model))
    assert stats["optimizer_steps"] == 1
    for key in ("whisper", "merged_qwen"):
        assert stats["before"][key] == stats["after"][key]
    for key in ("speech_adapter", "lora"):
        assert stats["updates"][key]["changed_tensors"] > 0
        assert stats["gradients"][key]["max_parameter_grad_l2"] > 0
    path = tmp_path / "step_1"
    save_joint_sft_checkpoint(model, path, step=1, manifest_sha256="2" * 64)
    load_joint_sft_checkpoint(other, path)
    assert _fingerprints(other) == stats["after"]
    for row in rows:
        plan = plans[row["id"]]
        _require_exact(_fixed_snapshot(model.eval(), None, row, plan), _fixed_snapshot(other, None, row, plan))


def test_gradient_check_is_per_group():
    import torch
    from stage01.train_sft_v2 import _touched_groups

    a, b = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.zeros(1))
    params = {"lora": [("a", a), ("b", b)]}
    a.grad, b.grad = torch.zeros_like(a), torch.ones_like(b)
    assert _touched_groups(params, None)["lora"]["max_parameter_grad_l2"] == 1
    for val in (0.0, float("nan"), float("inf")):
        b.grad.fill_(val)
        with pytest.raises(RuntimeError):
            _touched_groups(params, None)

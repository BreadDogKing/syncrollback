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

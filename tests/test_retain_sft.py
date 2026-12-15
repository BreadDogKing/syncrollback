import numpy as np
import pytest
import torch
import torch.nn.functional as F

from stage01.retain_schedule import schedule, verify_schedule, CHUNK
from stage01.retain_sft import RetainLoRA, build_tree, encode_turns, reference_logits, tree_logits
from stage01.train_multiturn_sft import build_teacher_forced_input
from test_stage01_pipeline_e2e import _build_tiny_backbone


@pytest.mark.parametrize("tail", [1, 160, 480, 15360])
def test_schedule_tracks_half_frames_and_rejects_shift(tail):
    ends = [i * CHUNK for i in range(1, 19)] + [18 * CHUNK + tail]
    rows = schedule(ends, lambda e, c, i: [15, 8, 0, 35][i % 4])
    assert [r["commit"] for r in rows[:3]] == [33, 55, 56]
    assert rows[-1]["encoder_start_sample"] > 0
    assert rows[-1]["commit_end"] == ends[-1]
    assert all(a["commit_end"] == b["commit_start"] for a, b in zip(rows, rows[1:]))
    rows[1]["commit_start"] += 320
    rows[1]["commit_end"] += 320
    with pytest.raises(ValueError):
        verify_schedule(ends, rows)


def example(holds):
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    model.whisper_left_context_ms = 15000
    trainer = RetainLoRA(model, rank=4, joint_adapter=True)
    ends = [CHUNK, 2 * CHUNK, 3 * CHUNK, 4 * CHUNK, 4 * CHUNK + 480]
    wav = np.linspace(-1, 1, ends[-1], dtype=np.float32)
    turns = list(zip(ends, [[8, 4], [], [7], [14], [4, 7]]))
    rows = schedule(ends, lambda e, c, i: holds[i])
    return trainer, wav, turns, rows


@pytest.mark.parametrize("holds", [[0] * 4, [35, 0, 15, 8]])
def test_tree_matches_differentiable_teacher(holds):
    trainer, wav, turns, rows = example(holds)
    model = trainer.backbone
    system, parts = encode_turns(model, wav, turns, True, rows)
    tree = build_tree(system, parts)
    actual = tree_logits(model, tree)
    model.llm.get_base_model().model.recompute_retain_layers = False
    labels = torch.tensor([x for _, ids in turns for x in [*ids, model._im_end_id]])
    assert torch.equal(labels, tree.labels)
    if any(holds):
        expected = reference_logits(model, system, parts)
    else:
        x, positions, target = build_teacher_forced_input(model, wav, turns, natural_end=True)
        for left, right in ((x, tree.inputs), (positions, tree.predict), (target, labels)):
            assert torch.equal(left, right)
        expected = trainer.forward_logits(wav, turns, natural_end=True)[0].squeeze(0)
    params = [p for p in trainer.parameters() if p.requires_grad]
    losses = [F.cross_entropy(z, labels) for z in (actual, expected)]
    grads = [torch.autograd.grad(loss, params, retain_graph=True) for loss in losses]
    for a, b in [(actual, expected), tuple(losses), *zip(*grads)]:
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)


def test_mask_and_cross_turn_gradients():
    trainer, wav, turns, rows = example([35, 0, 15, 8])
    model = trainer.backbone
    system, parts = encode_turns(model, wav, turns, True, rows)
    tree = build_tree(system, parts)
    a, b, c = tree.branches[0]
    assert tree.positions[0, b] == tree.positions[0, a]
    assert not tree.mask[0, 0, b:, a:b].any()
    hidden = []
    hook = model.llm.get_base_model().model.layers[0].register_forward_hook(
        lambda m, args, output: hidden.append(output))
    logits = tree_logits(model, tree)
    hook.remove()
    n = len(parts[-1].labels)
    loss = F.cross_entropy(logits[-n:], tree.labels[-n:])
    grad, audio = torch.autograd.grad(loss, [hidden[0], parts[0].speech])
    assert grad[:, b:c].abs().sum() > 0 and audio[:, :-35].abs().sum() > 0
    assert grad[:, a:b].abs().sum() == 0 and audio[:, -35:].abs().sum() == 0
    with torch.no_grad():
        tree.inputs[:, a:b] += torch.randn_like(tree.inputs[:, a:b])
        changed = tree_logits(model, tree)
    assert torch.equal(logits[3:], changed[3:])
    assert not torch.equal(logits[:3], changed[:3])


@pytest.mark.parametrize("policy,trigger,expected", [
    ("probe_only", .5, [39, 10]),
    ("repeated_input_c2", .5, [48, 10]),
    ("probe_only", .99, [48, 1]),
])
def test_online_c2_receipt_and_commit(policy, trigger, expected):
    from stage01.run_stage1_streaming import stream_single_utterance
    from test_stage01_pipeline_e2e import _FakeStreamingModel, _TailTruncationProbe

    class Detector(_TailTruncationProbe):
        calls = 0

        def predict_probs(self, raw):
            self.calls += 1
            onset, unfinished, active = super().predict_probs(raw)
            return onset, unfinished * .9, active

    detector = Detector()
    model = _FakeStreamingModel()
    _, turns = stream_single_utterance(
        model, np.zeros(CHUNK + 320, dtype=np.float32), utt_id="x", tgt_lang="zh",
        policy=policy, chunk_ms=960, probe=detector, probe_trigger=trigger,
        enable_external_tail_truncation=False)
    assert model.committed_audio_frames == expected and detector.calls == 1
    assert turns[0]["selection"]["trigger"] == trigger
    assert turns[1]["actual_resubmitted_old_frames"] == expected[1] - 1
    assert all(t["accepted_ids"] == t["raw_draft_ids"] for t in turns)

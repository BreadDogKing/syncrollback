"""Exact CPU tests at the packed training / incremental Qwen Raw-KV interface."""
import numpy as np
import pytest
import torch
from test_stage01_pipeline_e2e import _build_tiny_backbone
from stage01.retain_sft import Turn, build_tree, tree_logits


def test_open_tree_keeps_prefix_without_empty_closure():
    system = torch.tensor([[[11.]]])
    def turn(offset, retain):
        x = torch.arange(offset, offset+6.).view(1,6,1)
        return Turn(x[:, :1], x[:, 1:3], x[:, 3:], 1, [2], retain)
    tree = build_tree(system, [turn(20, 2), turn(30, 0)], open_empty=True)
    idx = int(tree.predict[-1])
    seen = tree.mask[0, 0, idx]
    assert tree.inputs[0, seen, 0].tolist() == [11, 20, 31, 32, 33]
    assert tree.positions[0, seen].tolist() == list(range(5))


@torch.inference_mode()
def test_keep_zero_still_opens_and_final_drains():
    m = _build_tiny_backbone()
    state = m.init_streaming_state("zh")
    em = torch.randn(1, 18, 64)
    prefix, suffix = m._streaming_user_audio_prompt_embeds("zh")
    m.commit_turn(state, em, [], keep_audio_frames=0, open_empty=True)
    assert state.turn_is_open and state.open_streak == 1
    assert state.past_key_values.get_seq_length() == state.system_cache_len + prefix.size(1)
    m.commit_turn(state, em, [], keep_audio_frames=18, open_empty=True, is_final_turn=True)
    assert not state.turn_is_open and state.open_streak == 0
    assert state.total_committed_audio_frames == 18
    assert state.past_key_values.get_seq_length() == state.system_cache_len + prefix.size(1) + 18 + suffix.size(1) + 2


def make_parts(model, ids, q, zero_keep=False):
    system = model._streaming_system_prompt_embeds("zh")
    parts = []
    for i, body in enumerate(ids):
        final = i == len(ids)-1
        header, suffix = model._streaming_user_audio_prompt_embeds("zh", is_final_turn=final)
        width = (q if zero_keep and not i else
                 (q if i else 0) + (2 if final else 48))
        speech = torch.randn(1, width, system.shape[-1], dtype=system.dtype)
        close = torch.cat((suffix, model._encode_ids_embeds(body + [2, 13])), 1)
        parts.append(Turn(header, speech, close, suffix.size(1), body + [2], 0 if final else q))
    return system, parts


def cpu_sdpa(module, query, key, value, attention_mask, scaling=None, dropout=0., **kwargs):
    """Use FP64 attention reductions for unequal padded lengths on the CPU.
    Keep the actual Qwen projections, RoPE, cache, mask and BF16 output head.
    """
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    with torch.autocast("cpu", enabled=False):
        mask = attention_mask
        if mask is not None and mask.is_floating_point():
            mask = mask.double()
        y, weights = sdpa_attention_forward(module, query.double(), key.double(), value.double(),
                                           mask, scaling=scaling, dropout=dropout, **kwargs)
    return y.to(query.dtype), weights


@pytest.mark.parametrize("q", [0, 18])
@pytest.mark.parametrize("pattern", ["ET", "TET", "EEEEEEEEET", "EEEEEEEEEE", "TEETE"] + ["E"*i+"T" for i in range(2, 9)])
@torch.inference_mode()
def test_every_supervised_logit_matches_live_raw_kv(pattern, q):
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    from transformers.models.qwen3 import modeling_qwen3 as qwen
    # Custom attention is confined to this CPU model. Do not replace its forward or logits.
    qwen.ALL_ATTENTION_FUNCTIONS.register("test_fp64_sdpa", cpu_sdpa)
    model.llm.config._attn_implementation = "test_fp64_sdpa"
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_MASK_ATTENTION_FUNCTIONS.register("test_fp64_sdpa", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.llm.to(torch.bfloat16)
    model.dtype = torch.bfloat16
    ids = [[] if k == "E" else [8, 4] for k in pattern]
    system, parts = make_parts(model, ids, q, zero_keep=(pattern == "ET" and q == 18))
    tree = build_tree(system, parts, open_empty=True)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        expected = tree_logits(model, tree)
        state = model.init_streaming_state("zh")
        offset = 0
        history = [system]
        streak = 0
        physical = 0
        for i, (body, part) in enumerate(zip(ids, parts)):
            final = i+1 == len(parts)
            captured = []
            def force(_, args, out):
                captured.append(out.logits[0, -1].clone())
                scores = out.logits[0, -1]
                scores.fill_(-100)
                scores[part.labels[len(captured)-1]] = 100
            hook = model.llm.register_forward_hook(force)
            try:
                draft = model.draft_turn(state, part.speech, is_final_turn=final)
            finally:
                hook.remove()
            assert draft.draft_token_ids == body
            if not streak:
                history.append(part.prefix)
            for j, logits in enumerate(captured):
                visible = torch.cat(history+[part.speech, part.close[:, :part.suffix_size+j]], 1)
                query = int(tree.predict[offset])
                keys = tree.mask[0, 0, query]
                assert torch.equal(tree.inputs[:, keys], visible)
                assert torch.equal(tree.positions[0, keys], torch.arange(visible.size(1)))
                assert keys[query] and not keys[query+1:].any()
                assert torch.equal(expected[offset], logits), (pattern, q, i, j, (expected[offset]-logits).abs().max())
                offset += 1
            keep = part.speech.size(1)-part.retain
            model.commit_turn(state, part.speech, body, keep_audio_frames=keep, is_final_turn=final,
                              audio_source_start_sample=physical*320, open_empty=True)
            history.append(part.speech[:, :keep])
            physical += keep
            streak = streak+1 if not (body or final or streak == 8) else 0
            if not streak:
                history.append(part.close)
            assert state.turn_is_open == bool(streak) and state.open_streak == streak
            assert state.past_key_values.get_seq_length() == sum(x.size(1) for x in history)
            for layer in state.past_key_values.layers:
                assert layer.keys.shape[-2] == layer.values.shape[-2] == sum(x.size(1) for x in history)
        assert offset == len(tree.labels)
        assert not state.turn_is_open
        assert [f for span in state.turn_spans for f in range(*span.source_frame_span)] == list(range(physical))


@pytest.mark.parametrize("q", [0, 18])
def test_rolled_back_intervals_have_no_future_gradient(q):
    model = _build_tiny_backbone()
    system, parts = make_parts(model, [[4], [], [], [8]], q)
    for t in parts:
        t.speech.requires_grad_()
    tree = build_tree(system, parts, open_empty=True)
    out = tree_logits(model, tree)
    grad = torch.autograd.grad(out[-1].sum(), tree.inputs, retain_graph=True)[0]
    earlier = torch.autograd.grad(out[0].sum(), tree.inputs)[0]
    assert torch.count_nonzero(earlier[:, tree.predict[0]+1:]) == 0
    perturbed = tree.inputs.detach().clone()
    for left, right, commit in tree.branches:
        assert not tree.mask[0, 0, right:, left:right].any()
        assert not grad[:, left:right].count_nonzero()
        assert grad[:, left-1].abs().sum() > 0
        perturbed[:, left:right] += 100.
    tree.inputs = perturbed
    assert torch.equal(out[-2:], tree_logits(model, tree)[-2:])


@pytest.mark.parametrize("q", [0, 18])
def test_one_eos_per_draft_and_default_tree_unchanged(q):
    m = _build_tiny_backbone()
    ids = [[], [], [4, 9], [], [], [], [], [], [], [], [], [], []]
    system, parts = make_parts(m, ids, q)
    closed = build_tree(system, parts)
    explicit = build_tree(system, parts, open_empty=False)
    opened = build_tree(system, parts, open_empty=True)
    for name in ("inputs", "predict", "positions", "mask", "labels"):
        assert torch.equal(getattr(closed, name), getattr(explicit, name))
    assert closed.branches == explicit.branches
    assert torch.equal(tree_logits(m, closed), tree_logits(m, explicit))
    assert opened.labels.tolist() == closed.labels.tolist() == [v for body in ids for v in body+[2]]
    assert opened.labels.tolist().count(2) == len(ids)
    assert all(not any(end <= k < commit for k in opened.predict.tolist())
               for _, end, commit in opened.branches)


@pytest.mark.parametrize("natural", [False, True])
@torch.inference_mode()
def test_actual_stream_open_streak_and_partial_final(monkeypatch, natural):
    from stage01.run_stage1_streaming import stream_single_utterance
    model = _build_tiny_backbone()
    model.explicit_end_of_speech = True
    saved = []
    init = model.init_streaming_state

    def remember(tgt_lang):
        saved.append(init(tgt_lang))
        return saved[-1]
    monkeypatch.setattr(model, "init_streaming_state", remember)
    def force_eos(_, args, out):
        out.logits[0, -1, 2] = 100.
    hook = model.llm.register_forward_hook(force_eos)
    try:
        _, audits = stream_single_utterance(model, np.zeros(10*15360+480, np.float32),
                    utt_id="short", tgt_lang="zh", policy="fixed_holdback",
                    chunk_ms=960, fixed_quotas=[18]*10, natural_end=natural, open_empty=True)
    finally:
        hook.remove()
    assert [a["open_streak"] for a in audits] == list(range(1, 9)) + [0, 1, 0]
    assert [a["actual_resubmitted_old_frames"] for a in audits] == [0]+[18]*10
    assert [a["llm_draft_frames"] for a in audits] == [48]+[66]*9+[20]
    assert audits[-1]["end_of_speech_prompt"] == natural
    assert not saved[0].turn_is_open and audits[-1]["R_frames"] == 0
    assert sum(a["keep_audio_frames"] for a in audits) == saved[0].total_committed_audio_frames == 482


@torch.inference_mode()
def test_open_zero_keep_fixed_stream():
    from stage01.run_stage1_streaming import stream_single_utterance
    m = _build_tiny_backbone()
    def eos(_, args, output):
        output.logits[0, -1, 2] = 100.
    handle = m.llm.register_forward_hook(eos)
    try:
        _, rows = stream_single_utterance(m, np.zeros(5760+480, dtype=np.float32),
                 utt_id="zero", tgt_lang="zh", policy="fixed_holdback", chunk_ms=360,
                 fixed_quotas=[18], open_empty=True)
    finally:
        handle.remove()
    assert [(r["R_frames"], r["keep_audio_frames"], r["open_streak"]) for r in rows] == [
        (18, 0, 1), (0, 20, 0)]


def test_training_gradients_preserve_every_empty_eos():
    from stage01.retain_sft import RetainLoRA, audio_digest
    from stage01.retain_schedule import schedule
    m = _build_tiny_backbone()
    m.whisper_left_context_ms = 15000
    model = RetainLoRA(m, rank=4, open_empty=True)
    wav = np.zeros(2*15360+480, np.float32)
    ends = [15360, 30720, len(wav)]
    plan = dict(pcm_sha256=audio_digest(wav), turns=schedule(ends, lambda *_: 18))
    loss, _, _, tree, logits = model(wav, list(zip(ends, [[], [], [8]])), True,
                                     plan, return_evidence=True)
    assert tree.labels.tolist() == [2, 2, 8, 2]
    logits.retain_grad()
    loss.backward()
    assert (logits.grad[:2, 2] < 0).all()
    assert all(p.grad is not None and p.grad.isfinite().all()
               for p in model.parameters() if p.requires_grad)


def test_talk_cluster_bootstrap_counts_and_no_empty_body_average():
    from stage01.open_metrics import teacher_summary
    def row(n, stop):
        return dict(n=n, p=.5, eos=stop, action=.7, condition=1., first=1.7,
                    ce=n*1.2, end_ce=.5)
    rows = [dict(split="unseen", talk=t, turns=[row(1, False), row(0, True),
                row(1, s), row(1, False)]) for t, s in [("a", True), ("a", True), ("b", False)]]
    result = teacher_summary(rows)["groups"]
    assert result["unseen/ET"]["false_eos_count"] == 2
    assert result["unseen/ET"]["talks"] == 2
    assert result["unseen/ET"]["false_eos_rate"]["ci95"] == [0., 1.]
    assert result["unseen/TE"]["body_ce"] is None


@pytest.mark.parametrize("q", [0, 18])
@pytest.mark.parametrize("enabled", [False, True])
def test_milestone_teacher_and_development_use_same_slices(q, enabled):
    from stage01.open_evaluate import development, teacher
    from stage01.retain_schedule import schedule
    from stage01.retain_sft import audio_digest
    from unittest.mock import patch

    model = _build_tiny_backbone()
    model.whisper_left_context_ms = 15000
    model.explicit_end_of_speech = True
    wav = np.zeros(3*15360+480, dtype=np.float32)
    job = dict(t=1, a=2, prefix=[[]])
    paths = development(model, job, wav, q, enabled)
    for rows in paths.values():
        assert [r["old"] for r in rows] == [0, q, q, q]
        assert rows[-1]["open_streak"] == 0
    assert paths["wait"][1]["open_streak"] == (2 if enabled else 0)
    ends = [15360, 30720, 46080, len(wav)]
    plan = dict(fixed=q, pcm_sha256=audio_digest(wav), turns=schedule(ends, lambda *_: q))
    item = dict(row=dict(id="talk_01", natural_end=True), plans=[plan, plan], pcm=audio_digest(wav),
                index=0, step=None)
    with patch("stage01.open_evaluate._audio", return_value=(wav, list(zip(ends,[[],[],[9],[8]])))):
        stats = teacher(model, item, q, enabled)
    assert stats["talk"] == "talk" and [r["n"] for r in stats["turns"]] == [0,0,1,1]
    assert all(abs(r["condition"]+r["action"]-r["first"]) < 1e-6 for r in stats["turns"])


def test_teacher_and_dev_report_accounting():
    from stage01.open_metrics import dev_totals, latency
    seq = [dict(accepted_text="你好", end_sample=15360, old=0, frames=48,
                draft=48, ids=[3], reason="eos")]
    r = latency(seq, "你好", 15360)
    summary = dev_totals([dict(r, label=vote) for vote in "CDBXM"])
    assert summary["covered"] == 3 and summary["clean"] == 1
    assert summary["laal"] == 960 and summary["longest_gap"] == 960

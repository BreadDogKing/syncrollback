import sys, time, json

sys.modules.setdefault("bitsandbytes", None)
from pathlib import Path
import torch
import numpy as np
from acoustic import read, pcm
from bench import load_model
from proposed_modules.backbone_simulsense import (
    _clone_dynamic_cache,
    autocast_context,
    fast_doa_observer_context,
)
from stage01.alignatt_diagnostic import AlignmentRows
from stage01.causal_replay import decision
from stage01.run_stage1_streaming import load_probe_checkpoint
from proposed_modules.word_completeness_probe import extract_tail_boundary_candidates


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)


def forced(m, state, emb, ids, final, columns):
    a, b = m._streaming_user_audio_prompt_embeds("zh", is_final_turn=final)
    obs = AlignmentRows(m.llm.config, len(ids))
    prompt = torch.cat([a, emb, b, m._encode_ids_embeds(ids)], 1)
    with fast_doa_observer_context(obs), autocast_context(m.device, m.dtype):
        m.llm(
            inputs_embeds=prompt,
            past_key_values=_clone_dynamic_cache(state.past_key_values),
            use_cache=True,
            return_dict=True,
        )
    return obs.finish(len(ids), columns)


def encode(m, w, start, end, old=0):
    raw, emb = m.encode_speech_with_raw_states(context_wav=w[:end], cur_samples=end - start + old * 320)
    sl = m.last_speech_slice
    s = sl["encoder_start_sample"] + 320 * sl["raw_start_frame"]
    n = emb.shape[1]
    assert n == raw.shape[1] == sl["raw_end_frame"] - sl["raw_start_frame"] and s == start - old * 320
    assert n >= old and sl["encoder_start_sample"] == max(0, s - 240000)
    return (
        raw,
        emb,
        dict(
            **sl,
            start=s,
            cut=end,
            frames=n,
            received=min(n, (start - s) // 320),
            rounding=s + n * 320 - end,
        ),
    )


def signature(state, d):
    span = state.turn_spans[-1]
    return dict(
        ids=d.draft_token_ids,
        stop=d.stop_reason.value,
        kv=int(state.past_key_values.get_seq_length()),
        audio_span=span.audio_span,
        text_span=span.text_span,
        accepted=state.committed_token_ids.copy(),
    )


@torch.inference_mode()
def collect(m, x, idx, out, probe):
    w = pcm(x)
    state = m.init_streaming_state("zh")
    check = idx < 10
    ref = m.init_streaming_state("zh") if check else None
    columns = []
    times = []
    turns = []
    for i, start in enumerate(range(0, len(w), 15360)):
        end = min(len(w), start + 15360)
        final = end == len(w)
        raw, emb, sl = encode(m, w, start, end)
        n = sl["frames"]
        drift = []
        if check and i and (final or i == 1 or i == 17):
            for old in [1, 17, 35]:
                _, _, test = encode(m, w, start, end, old)
                drift.append(test)
        if check:
            before = m.draft_turn(ref, emb, is_final_turn=final)
            m.commit_turn(ref, emb, before.draft_token_ids, keep_audio_frames=n, is_final_turn=final)
        obs = AlignmentRows(m.llm.config)
        obs.check = check
        t = time.perf_counter()
        d = m.draft_turn(state, emb, observer=obs, is_final_turn=final)
        ids = d.draft_token_ids
        columns.extend(range(*obs.audio))
        times.extend(range(start, start + 320 * n, 320))
        assert obs.audio[1] - obs.audio[0] == n and times[-1] < end
        a, stats = obs.finish(len(ids), columns)
        elapsed = time.perf_counter() - t
        if check and i < 3:
            other, log = forced(m, state, emb, ids, final, columns)
            assert log["positions"] == stats["positions"]
            diff = other.argmax(-1) != a.argmax(-1)
            margin = a.topk(2, -1).values.diff(dim=-1).abs().squeeze(-1)
            stats.update(
                tf_max=float((a - other).abs().max()),
                tf_mean=float((a - other).abs().mean()),
                tf_peaks=int(diff.sum()),
                tf_n=diff.numel(),
                tf_near=int((diff & (margin < 0.001)).sum()),
            )
        m.commit_turn(state, emb, ids, keep_audio_frames=n, is_final_turn=final)
        sig = signature(state, d)
        assert sig["audio_span"] == obs.audio and sig["text_span"][0] == stats["positions"][0] + 1
        if check:
            assert sig == signature(ref, before), "observer changed trajectory"
        raw = raw[0].detach().cpu()
        p, u, v = (z[0] for z in probe.predict_probs(raw.unsqueeze(0)))
        peaks = extract_tail_boundary_candidates(p, u, v, max_subword_holdback_frames=35)
        pred = decision(probe, raw)
        onset = decision(probe, raw, "onset")
        chunks = [m.tokenizer.decode(ids[:k], skip_special_tokens=True) for k in range(len(ids) + 1)]
        assert chunks[-1] == d.draft_text
        turns.append(
            dict(
                **sig,
                idx=idx,
                turn=i,
                final=final,
                sl=sl,
                tests=drift,
                text=d.draft_text,
                parts=chunks,
                checked=check,
                stats=stats,
                elapsed=elapsed,
                probe=pred,
                onset=onset,
                vad=v.tolist(),
                candidates=[z.frame_idx for z in peaks.candidates],
                columns=columns.copy(),
                samples=times.copy(),
                mass_mean=float(a.sum(-1).mean()),
            )
        )
        if idx != 9:
            np.save(out / f"att{idx}_{i}.npy", a.numpy())
    save(out / f"turns{idx}.json", turns)
    print("OK", idx, len(turns), flush=True)


if __name__ == "__main__":
    run, out = map(Path, sys.argv[1:3])
    rank, world = map(int, sys.argv[3:5])
    m = load_model(rank)
    cfg = m.llm.config
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads) == (36, 32, 8)
    print("MODEL", m.dtype, cfg._attn_implementation, flush=True)
    probe = load_probe_checkpoint(
        "runs/en_zh_960ms_3track_20261214_r1/train_r1/npu_run/C2.pt", torch.device("cpu")
    )
    for i, x in enumerate(read(run / "panel.jsonl")):
        if i % world == rank:
            collect(m, x, i, out, probe)

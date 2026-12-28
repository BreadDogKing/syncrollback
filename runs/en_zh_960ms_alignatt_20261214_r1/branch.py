"""Paired fork, frozen committed token history. All continuations default to no retain."""

import sys, json
from pathlib import Path
from collect import encode, save, load_model, pcm, read, signature, torch
from proposed_modules.backbone_simulsense import _clone_dynamic_cache
from copy import copy
import hashlib


def clone(state):
    s = copy(state)
    s.committed_token_ids = state.committed_token_ids.copy()
    s.turn_spans = state.turn_spans.copy()
    s.past_key_values = _clone_dynamic_cache(state.past_key_values)
    return s


def h(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def forks(m, rec, cut, trajectory):
    w = pcm(rec)
    state = m.init_streaming_state("zh")
    k = cut["turn"]
    features = {}
    for j, t in enumerate(trajectory):
        _, emb, sl = encode(m, w, j * 15360, t["sl"]["cut"])
        assert sl == t["sl"]
        features[j] = emb
        if j < k:
            m.commit_turn(state, emb, t["ids"], keep_audio_frames=emb.shape[1], is_final_turn=False)
            assert (
                state.past_key_values.get_seq_length() == t["kv"]
                and state.committed_token_ids == t["accepted"]
            )
    emb = features[k]
    t = trajectory[k]
    d = m.draft_turn(state, emb, is_final_turn=False)
    assert d.draft_token_ids == t["ids"] and d.stop_reason.value == t["stop"]
    pre = state.past_key_values.get_seq_length()
    candidates = {}
    paths = {}
    for arm, R in cut["plans"].items():
        u = clone(state)
        m.commit_turn(u, emb, t["ids"], keep_audio_frames=emb.shape[1] - R, is_final_turn=False)
        assert u.committed_token_ids == t["accepted"] and u.past_key_values.get_seq_length() == t["kv"] - R
        assert u.turn_spans[-1].audio_span[1] == t["audio_span"][1] - R
        start = t["sl"]["cut"]
        first = trajectory[k + 1]
        if R not in candidates:
            _, x, sl = encode(m, w, start, first["sl"]["cut"], R)
            candidates[R] = (x, sl)
        ref, sl = candidates[R]
        assert sl["start"] == t["sl"]["start"] + (emb.shape[1] - R) * 320 and sl["received"] == R
        new = ref.clone()
        if R and arm == "frozen":
            new[:, :R] = emb[:, -R:]
        assert torch.equal(ref[:, R:], new[:, R:])
        suffix = []
        for j in range(k + 1, len(trajectory)):
            x = new if j == k + 1 else features[j]
            final = trajectory[j]["final"]
            o = m.draft_turn(u, x, is_final_turn=final)
            m.commit_turn(u, x, o.draft_token_ids, keep_audio_frames=x.shape[1], is_final_turn=final)
            sig = signature(u, o)
            if R == 0:
                assert json.loads(json.dumps(sig)) == {key: trajectory[j][key] for key in sig}, "R0 drift"
            suffix.append(dict(**sig, text=o.draft_text))
        paths[arm] = dict(
            planned=R,
            receipt=sl,
            kept=emb.shape[1] - R,
            fresh_sha=h(new[:, R:]),
            old_sha=h(new[:, :R]) if R else None,
            origin_sha=h(emb[:, -R:]) if R else None,
            suffix=suffix,
        )
        assert state.past_key_values.get_seq_length() == pre
    assert paths["oracle"]["fresh_sha"] == paths["frozen"]["fresh_sha"]
    assert paths["frozen"]["old_sha"] == paths["frozen"]["origin_sha"]
    return dict(cut=cut, pre_kv=pre, accepted=t["accepted"], branches=paths)


def main(run, out, rank, world):
    m = load_model(rank)
    panel = read(run / "panel.jsonl")
    for j, c in enumerate(read(run / "cases.jsonl")):
        if j % world != rank:
            continue
        i = c["idx"]
        traj = json.loads((run / "collect_r1/npu_run" / f"turns{i}.json").read_text())
        row = forks(m, panel[i], c, traj)
        save(out / f"case{j}.json", row)
        print("OK", j, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]), *map(int, sys.argv[3:5]))

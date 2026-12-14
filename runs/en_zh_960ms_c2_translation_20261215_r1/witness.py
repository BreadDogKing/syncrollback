"""Post-hoc two-utterance diagnostic. Clean intervention at the last commit."""
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
import sys
sys.modules.setdefault("bitsandbytes",None)
import torch
from acoustic import pcm, read
from bench import load_model
from proposed_modules.backbone_simulsense import _clone_dynamic_cache
from stage01.causal_replay import decision
from stage01.run_stage1_streaming import load_probe_checkpoint
from stage01.causal_boundaries import CHUNK, FRAME


def digest(x):
    return sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def fixed_suffix(old, fresh):
    result = torch.cat((old, fresh), dim=1) if old.shape[1] else fresh.clone()
    assert digest(result[:,old.shape[1]:])==digest(fresh)
    if old.shape[1]:
        assert digest(result[:,:old.shape[1]])==digest(old)
    return result


def inspect_native(x, ref):
    a, b = x.detach().cpu().contiguous(), ref.detach().cpu().contiguous()
    assert a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    different = (a.view(torch.int16)!=b.view(torch.int16))
    report = dict(dtype=str(a.dtype), device_equal=bool(torch.equal(x,ref)),
                  different_bits=int(different.sum()),different_values=int((a!=b).sum()),
                  signed_zero=int((different & (a==0) & (b==0)).sum()),
                  max_error=float((a.float()-b.float()).abs().max()),
                  byte_copy_agrees=digest(a)==sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
    print("NATIVE_SLICE",report,flush=True)
    return report


def clone(state):
    u = copy(state)
    u.committed_token_ids = state.committed_token_ids.copy()
    u.turn_spans = state.turn_spans.copy()
    u.past_key_values = _clone_dynamic_cache(state.past_key_values)
    return u


def encode(model, wave, i, old):
    start = i*CHUNK-old*FRAME
    end = min(len(wave),(i+1)*CHUNK)
    raw, emb = model.encode_speech_with_raw_states(wave[:end],end-start)
    info = model.last_speech_slice
    assert info["encoder_start_sample"]==0 and info["raw_start_frame"]*FRAME==start
    assert emb.shape[1]==info["raw_end_frame"]-info["raw_start_frame"]>=old
    return raw[0].cpu(),emb


@torch.inference_mode()
def fork(model, detector, rec, rows, source, k):
    wave = pcm(rec)
    base = rows[source]["turns"]
    state = model.init_streaming_state("zh")
    for i in range(k+1):
        t = base[i]
        raw, emb = encode(model,wave,i,t["actual_resubmitted_old_frames"])
        d = model.draft_turn(state,emb,is_final_turn=False)
        assert d.draft_token_ids==t["accepted_ids"]
        if i<k:
            model.commit_turn(state,emb,d.draft_token_ids,keep_audio_frames=t["committed_audio_frames"],
                              is_final_turn=False)
    delta = {a:rows[a]["turns"][k]["planned_retain_frames"] for a in rows}
    delta["c2"] = decision(detector,raw)["planned"]
    delta["cap"] = 35
    history = state.committed_token_ids+d.draft_token_ids
    prestep = state.past_key_values.get_seq_length()
    future = {j:encode(model,wave,j,0)[1] for j in range(k+1,len(base))}
    variants = []
    for n in sorted(set(delta.values())):
        _, actual = encode(model,wave,k+1,n)
        native = inspect_native(actual[:,n:],future[k+1])
        for reuse in ([False,True] if n else [False]):
            u = clone(state)
            model.commit_turn(u,emb,d.draft_token_ids,keep_audio_frames=emb.shape[1]-n,is_final_turn=False)
            assert u.committed_token_ids==history
            assert u.turn_spans[-1].audio_span[1]-u.turn_spans[-1].audio_span[0]==emb.shape[1]-n
            x = fixed_suffix(emb[:,-n:] if reuse else actual[:,:n],future[k+1])
            initial = digest(x)
            assert digest(x[:,n:])==digest(future[k+1])
            suffix = []
            for j in range(k+1,len(base)):
                vec = x if j==k+1 else future[j]
                final = base[j]["is_final_turn"]
                o = model.draft_turn(u,vec,is_final_turn=final)
                ids = o.draft_token_ids
                if source=="zero" and n==0 or (j==k+1 and n==delta[source] and not reuse):
                    assert ids==base[j]["accepted_ids"]
                suffix.append(dict(turn=j,ids=ids,text=o.draft_text,stop=o.stop_reason.value,
                                   immediate=not ids and o.stop_reason.value=="eos"))
                model.commit_turn(u,vec,ids,keep_audio_frames=vec.shape[1],is_final_turn=final)
            assert digest(x)==initial
            variants.append(dict(n=n,reuse=reuse,native=native,start=(k+1)*CHUNK-n*FRAME,end=(k+1)*CHUNK,
                                 kept=emb.shape[1]-n,new_sha=digest(x[:,n:]),
                                 old_sha=digest(x[:,:n]) if n else None,suffix=suffix))
            assert state.past_key_values.get_seq_length()==prestep
    return dict(id=rec["id"],word=rec["cuts"][k]["index"],source=source,k=k,plans=delta,
                committed=history,variants=variants)


def main(run,out):
    old = run.parent/"en_zh_960ms_3track_20261214_r1"
    records = read(old/"input/mfa.jsonl")
    refs = {a:read(old/f"mfa_r2/npu_run/{a}.jsonl") for a in ("zero","fixed","mfa")}
    model = load_model(0)
    detector = load_probe_checkpoint(old/"train_r1/npu_run/C2.pt",torch.device("cpu"))
    with (out/"forks.jsonl").open("x",buffering=1) as f:
        for i,k in ((5,0),(3,2),(3,3)):
            rows = {a:v[i] for a,v in refs.items()}
            rec = records[i]
            assert all(row["id"]==rec["id"] for row in rows.values())
            for source in (["zero"] if k==0 else ["zero","mfa"]):
                row = fork(model,detector,rec,rows,source,k)
                assert len({v["new_sha"] for v in row["variants"]})==1
                print(json.dumps(row,ensure_ascii=False),file=f)
                print("PAIR",i,k,source,len(row["variants"]))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:3]))

"""Run a single source-clock intervention per talk without reference text."""
import copy
import functools
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.modules["bitsandbytes"] = None
import jieba
import torch
from proposed_modules.adaptive_acoustic import AcousticDetector, tail_probabilities
from proposed_modules.backbone_simulsense import WhisperQwenSTModel, _clone_dynamic_cache
from proposed_modules.coverage_state import LEGACY_K8
from proposed_modules.device_compat import set_local_device, synchronize_device
from proposed_modules.fast_doa_observer import FastDOAObserver
from proposed_modules.joint_sft_checkpoint import PROTOCOL, sha256
from stage01.retain_sft import audio_digest
from stage01.run_stage1_streaming import load_probe_checkpoint
from stage01.train_probe import load_wav_segment
from commit_policy import ARMS, decide, margin, units


def clone(state):
    obj = copy.copy(state)
    obj.past_key_values = _clone_dynamic_cache(state.past_key_values)
    obj.committed_token_ids = state.committed_token_ids.copy()
    obj.turn_spans = copy.deepcopy(state.turn_spans)
    return obj


def signature(state):
    cache = state.past_key_values
    length = int(cache.get_seq_length())
    h = hashlib.sha256(json.dumps([length, state.committed_token_ids,
                      [vars(s) for s in state.turn_spans]], sort_keys=True).encode())
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            assert tensor.shape[-2] == length
            h.update(tensor.contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def tick():
    synchronize_device(device)
    return time.perf_counter()


def decode(ids):
    return model.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


@functools.lru_cache(maxsize=8192)
def piece(tok):
    return model.tokenizer.decode([tok], skip_special_tokens=False, clean_up_tokenization_spaces=False)


def hook(module, args, output):
    top.append(torch.topk(output.logits[0, -1].float(), 32))


def generate(state, emb, t, final):
    top.clear()
    draft = model.draft_turn(state, emb, observer=observer, max_new_tokens=48,
                             is_final_turn=final, source_frame_start=t*48)
    ids = draft.draft_token_ids
    assert draft.num_audio_frames_in_turn == emb.shape[1] and len(top) == len(ids)+1
    vals = torch.stack([x.values for x in top]).cpu().tolist()
    idx = torch.stack([x.indices for x in top]).cpu().tolist()
    # Keep the actual greedy token first even on ties.
    for pos, token in enumerate(ids):
        if idx[pos][0] != token:
            loc = idx[pos].index(token)
            assert vals[pos][loc] == vals[pos][0]
            idx[pos][0], idx[pos][loc] = token, idx[pos][0]
    gaps = [margin(i, v, piece) for i, v in zip(idx[:-1], vals[:-1])]
    words = units(ids, decode, lambda text: jieba.lcut(text, HMM=False))
    return draft, dict(ids=ids, draft=decode(ids), prob=draft.draft_token_probs,
                       words=words, gap=[g[0] for g in gaps], collapsed=[g[1] for g in gaps],
                       raw_gap=[v[0]-v[1] for v in vals[:-1]], stop=draft.stop_reason.value)


def inspect(state, draft, t):
    # No word annotation enters generation. Retain only head-averaged audio attention.
    length = int(state.past_key_values.get_seq_length())
    assert all(x.keys.shape[-2] == x.values.shape[-2] == length for x in state.past_key_values.layers)
    old = []
    for s in state.turn_spans:
        assert 0 <= s.audio_span[0] < s.audio_span[1] <= length
        old.append([*s.source_frame_span, *s.audio_span])
    assert len(old) == t and all(row[:2] == [48*i,48*(i+1)] for i,row in enumerate(old))
    maps = draft.audio_column_map
    mapped = not draft.observer_abstain and len(maps) == t+1
    if mapped:
        assert all([m["source_start_frame"],m["source_end_frame"],m["kv_start"],m["kv_end"]] == row
                   for row,m in zip(old,maps))
    readback = draft.draft_to_audio_readback
    return dict(length=length, spans=old, mapped=mapped, maps=maps,
                readback=readback.float().cpu().tolist() if mapped else [])


def run(row):
    wav = load_wav_segment(row["wav_path"], offset_sec=row["offset_sec"], duration_sec=row["duration_sec"])
    assert len(wav)==row['samples'] and audio_digest(wav)==row["pcm_sha256"]
    start=tick()
    state=model.init_streaming_state("zh")
    init=tick()-start
    groups=[(state, dict.fromkeys(ARMS))]
    paths={a:[] for a in ARMS}
    nodes=[]
    for t,left in enumerate(range(0,len(wav),15360)):
        end=min(len(wav),left+15360)
        final=end==len(wav)
        age=t-row['t']
        start=tick()
        raw,emb=model.encode_speech_with_raw_states(context_wav=wav[:end],cur_samples=end-left)
        sl=model.last_speech_slice
        actual=sl['encoder_start_sample']+320*sl['raw_start_frame']
        assert actual == left and raw.shape[1]==emb.shape[1] and (final or emb.shape[1]==48)
        silence=False
        request=0
        if not final:
            channels=probe.predict_probs(raw)
            request=int(detector.predict(tail_probabilities(channels,[48]))[0])
            silence=bool(channels[2][0,-30:].max().item()<.5)
        audio_time=tick()-start
        children=[]
        for state,arms in groups:
            assert state.turn_index==t
            start=tick()
            draft,rec=generate(state,emb,t,final)
            draft_time=tick()-start
            obs=inspect(state,draft,t)
            node=len(nodes)
            plans=defaultdict(dict)
            times={}
            for arm,pending in arms.items():
                begin=time.perf_counter()
                k,nxt=decide(arm,age,rec['words'],rec['gap'],pending,final or silence)
                times[arm]=time.perf_counter()-begin
                assert k in {0,*[u[1] for u in rec['words']]}
                assert not (age>=2 or final or silence) or k==len(rec['ids'])
                plans[k][arm]=nxt
            digest=signature(state) if len(plans)>1 else None
            nodes.append(dict(t=t,age=age,end=end,old=(left-actual)//320,frames=int(emb.shape[1]),
                              final=final,silence=silence,balanced=request,pre=digest,**rec,**obs))
            for ix,(k,subset) in enumerate(sorted(plans.items())):
                branch=state if ix==len(plans)-1 else clone(state)
                if digest:
                    assert signature(branch)==digest
                accepted=rec['ids'][:k]
                start=tick()
                text=decode(accepted)
                model.commit_turn(branch,emb,accepted,keep_audio_frames=emb.shape[1],
                                  audio_source_start_sample=left,is_final_turn=final)
                commit_time=tick()-start
                assert branch.total_committed_audio_frames==48*t+emb.shape[1]
                for arm in subset:
                    paths[arm].append(dict(node=node,k=k,text=text,encode=audio_time,draft=draft_time,
                                           decide=times[arm],commit=commit_time))
                children.append((branch,subset))
        groups=children
    return dict(case=row["case"],origin=row["t"],samples=len(wav),pcm=row['pcm_sha256'],init=init,
                nodes=nodes,paths=paths)


if __name__ == "__main__":
    root,job=map(Path,sys.argv[1:3])
    rank,n=map(int,sys.argv[3:5])
    import torch_npu
    assert torch.npu.device_count()==n
    device=set_local_device(rank)
    torch.manual_seed(20261211)
    home=root.parents[1]
    assert sha256(job/'events.jsonl')=='188844fe925b5c5671128a586757590702ab6318124948a658ae712bf4837924'
    ck=root/'runs/en_zh_960ms_sft_short_window_20261213_r1/npu_run/train/step_500'
    assert sha256(ck/'checkpoint.json')=='1efea1e71a0326430945e33d952e34422b02e7bd1d74e108600aae5d3bd7f9b4'
    print("RUNTIME",torch.__version__,torch_npu.__version__,torch.npu.get_device_name(rank),jieba.__version__)
    jieba.dt.cache_file=str(Path.cwd()/f"jieba.{rank}.cache")
    jieba.initialize()
    detector=AcousticDetector(job/'trees')
    probe=load_probe_checkpoint(job/'C2.pt',device)
    assert probe.in_proj.weight.device == device
    warm=torch.zeros((1,48,1280),device=device)
    assert detector.predict(tail_probabilities(probe.predict_probs(warm),[48])).shape==(1,)
    print('C2_DEVICE_OK',device,flush=True)
    model=WhisperQwenSTModel.from_simulsense_dir(**PROTOCOL,device=device,
             whisper_path=str(home/'models/whisper-large-v3'),qwen_path=str(home/'models/Qwen3-8B'),
             simulsense_dir=str(root/'assets/models/SimulSense/translation/en-zh'),joint_sft_checkpoint=str(ck))
    model.eval().requires_grad_(False)
    top=[]
    handle=model.llm.register_forward_hook(hook)
    observer=FastDOAObserver(LEGACY_K8)
    rows=list(map(json.loads,(job/'events.jsonl').open()))
    assert len(rows)==30
    with torch.inference_mode():
        for row in rows[rank::n]:
            started=time.time()
            data=run(row)
            target=Path(row["case"]+'.json')
            with target.open("x") as f:
                json.dump(data,f,ensure_ascii=False,allow_nan=False)
            print("CASE_DONE",row["case"],len(data["nodes"]),sha256(target),time.time()-started,flush=True)
    handle.remove()
    print("GATE_ONE_DONE",rank)

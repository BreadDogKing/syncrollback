from pathlib import Path
import sys, json, time
sys.modules.setdefault("bitsandbytes",None)
import torch
from acoustic import encoder, pcm, read
from stage01.retain_schedule import schedule, verify_schedule
from stage01.run_stage1_streaming import load_probe_checkpoint, extract_tail_boundary_candidates, acoustic_plan

def replay(root,out,rank,world):
    clock=time.monotonic()
    data=read(root.parent/'en_zh_960ms_sft_short_window_20261213_r1/train.jsonl')
    mapping=read(root/'mapping.jsonl')
    model=load_probe_checkpoint(root.parent/'en_zh_960ms_3track_20261214_r1/train_r1/npu_run/C2.pt',torch.device('cpu'))
    encode=encoder(rank)
    checked=set()
    def select(end,cur,i):
        raw=encode(audio[:end],cur)
        if raw.shape[1]*320!=cur:
            raise ValueError('nonfinal slice drift')
        probs=model.predict_probs(raw)
        boundary=extract_tail_boundary_candidates(*(p[0] for p in probs),max_subword_holdback_frames=35)
        return acoustic_plan(boundary,raw.shape[1])['planned']
    with (out/f'plan{rank}.jsonl').open('x',buffering=1) as f:
        for k,(row,m) in enumerate(zip(data[rank::world],mapping[rank::world],strict=True)):
            assert row['id']==m['id']
            ends=[t['end_sample'] for t in row['turns']]
            audio=pcm({**row,**m})
            assert len(audio)==ends[-1]
            dynamic=m['policy']=='c2'
            trace=schedule(ends,select if dynamic else lambda *args:m['fixed'])
            verify_schedule(ends,trace)
            cases=set()
            if dynamic:
                if ends[-1]%15360: cases.add('short')
                if max(t['retain'] for t in trace)==35: cases.add('cap')
                if trace[-1]['encoder_start_sample']: cases.add('left')
                if cases-checked:
                    assert schedule(ends,select)==trace
                    last=trace[-1]
                    assert encode(audio,last['cur_samples']).shape[1]==last['size']
                    print('RECHECK',k,sorted(cases))
                    checked.update(cases)
            print(json.dumps(dict(**m,turns=trace)),file=f)
            if k%25==0: print('REPLAY',k,round(time.monotonic()-clock,2))
    print('REPLAY_DONE',rank,checked,round(time.monotonic()-clock,2))

if __name__=='__main__':
    replay(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))

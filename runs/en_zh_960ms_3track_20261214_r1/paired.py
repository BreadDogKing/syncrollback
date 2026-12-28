"""Single locked prefix replay. No dev ranking or threshold arguments."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from acoustic import encoder, pcm, read
from assess import controls, save, ledger
from stage01.causal_boundaries import CHUNK, CAP, FRAME
from stage01.causal_probe_revision import choose_checkpoint
from stage01.causal_replay import paired_estimates, replay, summary
from stage01.run_stage1_streaming import load_probe_checkpoint

def validate(run):
    selection=json.loads((run/'natural_dev/selection.json').read_text())
    winner=choose_checkpoint(selection['table'])
    assert winner is not None and winner==selection['selected'] and len(selection['table'])==24
    path=run/'train_r1/npu_run'/f"{winner['arm']}{winner['epoch']}.pt"
    assert sha256(path.read_bytes()).hexdigest()==winner['sha256']
    manifest=run.parent/'en_zh_960ms_stage1_explore_20261214_r1/prefix.jsonl'
    inventory=json.loads((run/'input/inventory.json').read_text())
    frozen=json.loads((manifest.parent/'freeze.json').read_text())
    assert sha256(manifest.read_bytes()).hexdigest()==frozen['prefix']['sha256']
    assert sha256((run/'input/old.jsonl').read_bytes()).hexdigest()==inventory['hashes']['old']
    old=read(run/'input/old.jsonl')
    audit=iter(old)
    records=read(manifest)
    assert len(records)==128 and sum(len(r['cuts']) for r in records)==722
    for r in records:
        assert len(pcm(r))<=192000
        for i,cut in enumerate(r['cuts']):
            ref=next(audit)
            assert ref['id']==r['id'] and all(ref[k]==v for k,v in cut.items())
            ref['final_receipt']=i==len(r['cuts'])-1
    assert next(audit,None) is None
    b=summary(old)
    assert b['positive']==522 and b['feasible']==515 and b['tp']==184 and b['coverage']['full']==167
    return records,path,old

def main(run,out):
    records,path,old=validate(run)
    out=out/'evidence'
    out.mkdir(mode=0o700)
    model=load_probe_checkpoint(path,torch.device('cpu'))
    encode=encoder(0)
    windows={}
    for rec in records:
        audio=pcm(rec)
        features={}
        for cursor in range(0,len(audio),CHUNK):
            end=min(len(audio),cursor+CHUNK)
            # All utterances are <15 s, so all policy histories have identical context.
            start=max(0,cursor-CAP*FRAME)
            features[end,0]=encode(audio[:end],end-start)[0].clone()
            if cursor and end-cursor<=FRAME//2:
                features[end,0,"fresh"]=encode(audio[:end],end-cursor)[0].clone()
        windows[rec['id']]=features
    def get(rec):
        return windows[rec['id']]
    with (run/'prefix_once.lock').open('x') as f:
        print(sha256(path.read_bytes()).hexdigest(),file=f)
    rows=replay(records,get,model)
    ledger(out/'predictions.jsonl',rows)
    pairs,distribution=paired_estimates(rows,old)
    save(out/'paired_deltas.json',distribution)
    result=controls(records,get,model,rows,out)
    a,b=result['probe']['main'],summary(old)
    assert a['positive']==522 and a['feasible']==515 and b['tp']==184 and b['coverage']['full']==167
    passed=(a['precision'] is not None and a['precision']>=.95 and a['recall']>b['recall'] and a['full']>b['full']
            and a['silence']['rate']<=.05 and not a['over_cap'])
    result.update(weight_sha256=sha256(path.read_bytes()).hexdigest(),old=b,old_all=summary(old,False),
                  paired=pairs,point_pass=passed)
    save(out/'confirmation.json',result)
    print('POINT_PASS',passed)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

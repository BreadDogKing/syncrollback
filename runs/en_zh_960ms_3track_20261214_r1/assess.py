"""Natural development ranking, acoustic controls, and a separate stress diagnostic."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import torch

from acoustic import read
from stage01.causal_replay import decision, paired_estimates, replay, summary
from stage01.causal_probe_revision import choose_checkpoint
from stage01.run_stage1_streaming import load_probe_checkpoint

def save(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,allow_nan=False,indent=2)

def ledger(path,rows):
    with path.open('x') as f:
        for row in rows:
            print(json.dumps(row,allow_nan=False),file=f)

def controls(data,get,probe,rows,out):
    result={}
    vad_frames=min(35,round(sum(x['received'] for x in rows)/max(1,sum(x['vad'] for x in rows))))
    for policy in ('probe','vad','onset','mfa'):
        actual=rows if policy=='probe' else replay(data,get,probe,policy,vad_frames=vad_frames)
        total=sum(x['received'] for x in actual)
        fixed=replay(data,get,None,'fixed',total=total)
        ledger(out/f'{policy}.jsonl',actual)
        ledger(out/f'fixed_{policy}.jsonl',fixed)
        stats,by_talk=paired_estimates(actual,fixed)
        save(out/f'paired_{policy}.json',by_talk)
        result[policy]=dict(main=summary(actual),all=summary(actual,False),fixed=summary(fixed),
                            fixed_all=summary(fixed,False),delta=stats['full'])
    result['vad_frames']=vad_frames
    return result

def assess(run,out,train):
    out.mkdir(mode=0o700)
    data=read(run/'input/dev.jsonl')
    root=run/'dev_r1/npu_run'
    assert 'COMPLETE dev' in (root/'run.log').read_text()
    assert len(list(root.glob('*.pt')))==len(data)==391
    windows={rec['id']:torch.load(root/(rec['id']+'.pt'),map_location='cpu',weights_only=True) for rec in data}
    def get(rec):
        return windows[rec['id']]
    table=[]
    init=set()
    for epoch in range(1,9):
        orders=set()
        for arm in 'ABC':
            name=f'{arm}{epoch}'
            path=train/f'{name}.pt'
            info=torch.load(path,map_location='cpu',weights_only=True)
            init.add(info['init_sha'])
            orders.add(info['order_sha'])
            assert len(init)==len(orders)==1 and info['epoch']==epoch and info['arm']==arm
            model=load_probe_checkpoint(path,torch.device('cpu'))
            rows=replay(data,get,model)
            metrics=summary(rows)
            assert metrics['cuts']==2272 and metrics['positive']==1566 and metrics['negative']==452
            ledger(out/f'{name}.jsonl',rows)
            fixed=replay(data,get,None,'fixed',total=metrics['total'])
            table.append(dict(arm=arm,epoch=epoch,**metrics,fixed=summary(fixed)['full'],
                              sha256=sha256(path.read_bytes()).hexdigest()))
            print('DEV',name,metrics['precision'],metrics['recall'],metrics['full'],metrics['silence'],flush=True)
    selected=choose_checkpoint(table)
    save(out/'selection.json',dict(table=table,selected=selected))
    for x in ([selected] if selected else table[-3:]):
        name=f"{x['arm']}{x['epoch']}"
        dest=out/name
        dest.mkdir()
        probe=load_probe_checkpoint(train/f'{name}.pt',torch.device('cpu'))
        save(dest/'controls.json',controls(data,get,probe,read(out/f'{name}.jsonl'),dest))
        stress=[]
        for item in read(run/'stress.jsonl'):
            raw=windows[item['id']][item['cut'],0]
            stress.append(dict(**item,**decision(probe,raw)))
        ledger(dest/'stress.jsonl',stress)
        save(dest/'stress.json',{k:dict(n=sum(x['kind']==k for x in stress),
                      held=sum(x['kind']==k and x['planned']>0 for x in stress))
                      for k in ('before','after','end','silent')})
    print('SELECTED',selected)

if __name__=='__main__':
    assess(*map(Path,sys.argv[1:]))

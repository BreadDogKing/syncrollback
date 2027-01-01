"""Read-only trajectory checks. No semantic labels in routing or latency matching."""
from __future__ import annotations

import hashlib
import json
import math
from statistics import mean
from pathlib import Path

from omnisteval.data import Instance
from omnisteval.scoring import LAALScorer
from commit_policy import ARMS, decide


def chars(text):
    return ''.join(text.split())


def laal(prediction, reference, duration, emissions):
    if not emissions:
        return None
    ins = Instance(prediction=chars(prediction), reference=chars(reference), latency_unit='char',
                   source_length=duration, emission_ca=emissions)
    return float(LAALScorer(computation_aware=True).compute(ins))


def reach(node, word):
    lo, hi = word[0]//320, (word[1]+319)//320
    assert hi > lo and hi <= node['t']*48
    columns = []
    frames = set()
    for a,b,c,d in node['spans']:
        assert 0 <= c < d <= node['length'] and b-a == d-c
        frames.update(range(a,b))
    for m in node['maps']:
        for frame in range(max(lo, m['source_start_frame']), min(hi, m['source_end_frame'])):
            columns.append(m['column_start'] + frame - m['source_start_frame'])
    kv = all(i in frames for i in range(lo,hi))
    mapped = node['mapped'] and len(set(columns)) == hi-lo
    rb = node['readback']
    if mapped:
        assert len(rb) == len(node['ids'])
        assert all(len(row)==node['maps'][-1]['column_end'] for row in rb)
    mass = [sum(row[c] for c in columns) for row in rb] if mapped else []
    peak = any(max(range(len(row)), key=row.__getitem__) in columns for row in rb if any(row)) if mapped else False
    return dict(kv=kv, mapped=mapped, query=bool(rb), positive=any(x>0 for x in mass),
                peak=peak, max_mass=max(mass, default=0.))


def summarize(data, meta):
    goal=meta['source_lock']
    assert data['pcm']==meta['pcm_sha256'] and data['origin']==goal['actual_trigger']
    assert data['samples']==meta['samples'] and data['case']==meta['case'] and goal['valid']
    assert set(data['paths'])==set(ARMS)
    L=goal['final']
    origin=data['origin']
    duration=data['samples']/16
    out={}
    for arm,path in data['paths'].items():
        assert len(path)==L+1
        waiting=None
        cost=data['init']
        finish=cost*1000
        emission=[]
        withheld=[]
        holds=[]
        texts=[]
        reached=[]
        decision_nodes=[]
        for t,edge in enumerate(path):
            node=data['nodes'][edge['node']]
            age=t-origin
            assert node['t']==t and node['age']==age and node['final']==(t==L)
            assert node['old']==0 and node['end']==min((t+1)*15360,meta['samples'])
            assert node['frames']==48 or t==L
            assert 0<=node['balanced']<=35 and (t<L or not node['balanced'])
            k,waiting=decide(arm,age,node['words'],node['gap'],waiting,node['final'] or node['silence'])
            assert k==edge['k'] and k in {0,*[u[1] for u in node['words']]}
            assert len(node['ids'])==len(node['prob'])==len(node['gap'])==len(node['collapsed'])
            if k<len(node['ids']):
                assert age in (0,1) and t<L and not node['silence']
                assert node['draft'].startswith(edge['text'])
                holds.append(t)
                withheld.append(node['draft'][len(edge['text']):])
                if len(holds)==1:
                    assert data['paths']['now'][t]['node']==edge['node'] and node['pre']
                    for prev,base in zip(path[:t],data['paths']['now'][:t],strict=True):
                        assert (prev['node'],prev['k'])==(base['node'],base['k'])
            if age in (0,1):
                decision_nodes.append(edge['node'])
            if holds and t>holds[0] and t<=holds[-1]+1:
                reached.append(reach(node,meta['word']))
            seconds=sum(edge[k] for k in ('encode','draft','decide','commit'))
            assert math.isfinite(seconds) and seconds>0
            cost+=seconds
            finish=max(finish,node['end']/16)+seconds*1000
            texts.append(edge['text'])
            emission.extend([finish]*len(chars(edge['text'])))
        text=''.join(texts)
        assert len(holds)<=2
        if holds:
            assert len(reached)==len(holds) and holds[-1]+1<=min(origin+2,L)
        out[arm]=dict(ca=laal(text,meta['target_text'],duration,emission), compute=cost, speech=duration/1000,
                      text=text, turns=texts, holds=holds, withheld=withheld, reach=reached,
                      cap=any(data['nodes'][a['node']]['stop']!='eos' for a in path),
                      empty=not chars(text), silence=sum(data['nodes'][a['node']]['silence'] for a in path),
                      empty_release=bool(holds and not chars(texts[holds[-1]+1])),
                      event=decision_nodes)
    return out


def read_all(directory, meta_file):
    meta={x['case']:x for x in map(json.loads,meta_file.open())}
    assert len(meta)==len({x['talk'] for x in meta.values()})==30
    result={}
    for path in sorted(directory.glob('rank_*/T*.json')):
        if not any(x.startswith("CASE_DONE "+path.stem+" ") and x.split()[3]==hashlib.sha256(path.read_bytes()).hexdigest()
                   for x in (path.parent/'log').read_text().splitlines()):
            continue
        assert path.stem not in result
        result[path.stem]=summarize(json.loads(path.read_bytes()),meta[path.stem])
    return dict(sorted(result.items()))


def aggregate(results, arm):
    rows=[row[arm] for row in results.values()]
    timed=[r['ca'] for r in rows if r['ca'] is not None]
    reach_rows=[r['reach'][-1] for r in rows if r['reach']]
    return dict(n=len(rows), delayed=sum(bool(r['holds']) for r in rows), wait_slots=sum(len(r['holds']) for r in rows),
                ca_n=len(timed), CA_LAAL_ms=mean(timed) if timed else None,
                RTF=sum(r['compute'] for r in rows)/sum(r['speech'] for r in rows),
                empty=sum(r['empty'] for r in rows), capped=sum(r['cap'] for r in rows),
                empty_release=sum(r['empty_release'] for r in rows),
                held_char=sum(len(chars(r['withheld'][0])) for r in rows if r['holds']),
                reach={k:sum(r[k] for r in reach_rows) for k in ('kv','mapped','query','positive','peak')})


if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1])
    results=read_all(folder,Path(sys.argv[2]))
    print('cases',len(results))
    if results:
        for arm in ARMS:
            print(arm,aggregate(results,arm))
    if len(sys.argv)>3:
        assert len(results)==30
        with open(sys.argv[3],'x') as f:
            json.dump(results,f,ensure_ascii=False,indent=1,allow_nan=False)

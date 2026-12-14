from collections import Counter
from pathlib import Path
import json
import random
from stage01.causal_boundaries import CHUNK, reference_cut

def generate(data):
    candidates={k:[] for k in ('end','before','after','silent')}
    seen=set()
    for rec in data:
        words=rec['word_intervals']
        def add(t,kind,priority=0):
            if not 320<=t<min(240000,rec['samples']) or t%CHUNK==0:
                return
            ref=reference_cut(words,t)
            if ref['category']!={'end':'boundary','before':'word','after':'word','silent':'silence'}[kind]:
                return
            if kind in ('before','after') and not ref['main']:
                return
            candidates[kind].append((priority,rec['id'],t,ref))
        for i,(s,e) in enumerate(words):
            nxt=words[i+1][0] if i+1<len(words) else rec['samples']
            add(e,'end',0 if e==nxt and i+1<len(words) else 1)
            if e-s>1280:
                add(e-960,'before')
                add(s+960,'after')
            if nxt-e>=1280:
                add((nxt+e)//2,'silent')
        if words[0][0]>=1280:
            add(words[0][0]//2,'silent')
    rng=random.Random(20261214)
    result=[]
    for k,c in candidates.items():
        rng.shuffle(c)
        n=0
        for priority,uid,t,ref in sorted(c,key=lambda x:x[0]):
            if (uid,t) in seen:
                continue
            seen.add((uid,t))
            result.append(dict(id=uid,kind=k,adjacent=k=='end' and not priority,cut=t,**ref))
            n+=1
            if n==(500 if k=='end' else 250):
                break
    return result

if __name__=='__main__':
    root=Path(__file__).parent
    data=list(map(json.loads,(root/'input/dev.jsonl').read_text().splitlines()))
    rows=generate(data)
    print(Counter(x['kind'] for x in rows),sum(x['adjacent'] for x in rows))
    with (root/'stress.jsonl').open('x') as f:
        for x in rows:
            print(json.dumps(x),file=f)

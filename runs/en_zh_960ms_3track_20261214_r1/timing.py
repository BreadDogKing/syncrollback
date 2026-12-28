from itertools import groupby
from pathlib import Path
import json
from statistics import mean
import numpy as np

def timing(rows):
    durations=[]
    max_slow=[]
    peaks=[]
    recover=[]
    unresolved=0
    by_utt=[]
    for row in rows:
        turns=row['turns']
        costs=[x['turn_compute_ms'] for x in turns]
        durations.extend(costs)
        prev=0.
        backlog=[]
        for t in turns:
            end=t['chunk_end_ms']
            backlog.append(max(0.,prev-end))
            prev=max(prev,end)+t['turn_compute_ms']
        peak=max(backlog)
        peaks.append(peak)
        recovery=0
        if peak>0:
            start=backlog.index(peak)
            recovery=next((i-start for i in range(start+1,len(backlog)) if not backlog[i]),None)
            if recovery is None:
                unresolved+=1
            else:
                recover.append(recovery)
        slow=max([len(list(g)) for b,g in groupby(costs,lambda x:x>960) if b] or [0])
        max_slow.append(slow)
        by_utt.append(dict(id=row['id'],backlog=backlog,max_slow=slow,recovery=recovery))
    laal=[r['CA_LAAL_ms'] for r in rows if r.get('CA_LAAL_ms') is not None]
    return dict(n=len(rows),turns=len(durations),rtf=sum(durations)/sum(x['turns'][-1]['chunk_end_ms'] for x in rows),
        p50=float(np.percentile(durations,50)),p95=float(np.percentile(durations,95)),
        ca_laal=mean(laal) if laal else None,slow=sum(x>960 for x in durations),max_slow=max(max_slow),
        peak_ms=max(peaks),unresolved=unresolved,recovery=recover,per_utterance=by_utt)

def main(root):
    result={}
    for arm in ('unmerged_batch','merged_batch'):
        for split,n in [('sanity15',15),('holdout20',20)]:
            baseline=None
            for index in range(1,5):
                label=f'{arm}_{index}_{split}'
                rows=list(map(json.loads,(root/f'{label}.jsonl').read_text().splitlines()))
                assert len(rows)==n
                if baseline is None:
                    baseline=rows
                assert [x['id'] for x in rows]==[x['id'] for x in baseline]
                t=timing(rows)
                t['changed']=sum(x['prediction']!=y['prediction'] for x,y in zip(rows,baseline))
                result[label]=t
                print(label,{k:v for k,v in t.items() if k!='per_utterance'})
    with (root.parents[1]/'abba_metrics.json').open('x') as f:
        json.dump(result,f,indent=2)
if __name__=='__main__':
    main(Path(__file__).parent/'abba_r2/npu_run')

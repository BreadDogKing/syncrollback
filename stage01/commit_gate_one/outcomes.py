"""Paired target utility and delay-matched fixed-policy counterfactuals."""
from __future__ import annotations
from statistics import mean
from collections import Counter
import math
import random
import json
from pathlib import Path
from measure import ARMS, aggregate, chars


def paired(old, new):
    assert old in ('ok','wrong','omit','double') and new in ('ok','wrong','omit','double')
    return int(new=='ok')-int(old=='ok')


def matched(metrics, arm):
    """Randomize between two fixed schedules by mean latency alone, never by quality."""
    key='CA_LAAL_ms'
    assert all(x['ca_n']==x['n'] for x in metrics.values())
    knots=sorted((metrics[k][key],k) for k in ('now','fixed_tail','wait1','wait2'))
    goal=metrics[arm][key]
    for (a,lo),(b,hi) in zip(knots,knots[1:]):
        if a<=goal<=b and b>a:
            beta=(goal-a)/(b-a)
            return {lo:1-beta,hi:beta}
    return None


def interval(deltas):
    # Paired talk bootstrap for descriptive development diagnostics.
    rng=random.Random(20261227)
    sample=sorted(mean(rng.choices(deltas,k=len(deltas))) for _ in range(10000))
    return [sample[249],sample[9749]]


def compute(results, judgments):
    assert set(results)==set(judgments)
    stats={a:aggregate(results,a) for a in ARMS}
    for a in ARMS:
        detail=stats[a]
        delta={}
        loss=Counter()
        held_good=[]
        after=[]
        for key,r in results.items():
            j=judgments[key]
            v=paired(j['now']['label'],j[a]['label'])
            if v<0:
                loss[j[a]['label']]+=1
            delta[key]=v
            assert j[a]['reason'].strip()
            if r[a]['holds']:
                h=j[a]['good']
                suffix=j[a]['suffix']
                assert type(h) is int and type(suffix) is int and 0<=suffix<=h<=len(chars(r[a]['withheld'][0]))
                held_good.append(h)
                after.append(suffix)
        wins=[k for k,v in delta.items() if v==1]
        harms=[k for k,v in delta.items() if v==-1]
        detail.update(wins=wins,harms=harms,loss_types=dict(loss),net=sum(delta.values()),
                      utility=mean(delta.values()),ci95=interval(list(delta.values())),
                      labels=dict(Counter(x[a]['label'] for x in judgments.values())),
                      correct_held=sum(held_good),suffix_total=sum(after),
                      suffix_nonzero=sum(v>0 for v in after),suffix_mean=mean(after) if after else None)
    for a in ('gap','la2'):
        mix=matched(stats,a)
        if mix:
            expected={k:sum(w*stats[arm][k] for arm,w in mix.items()) for k in
                      ('utility','CA_LAAL_ms','RTF','net','delayed','suffix_total','correct_held')}
            assert math.isclose(expected['CA_LAAL_ms'],stats[a]['CA_LAAL_ms'])
            expected['gain_vs_fixed']=stats[a]['utility']-expected['utility']
            stats[a]['matched_fixed']=dict(weights=mix,expectation=expected)
    return stats


def oracle(judgments):
    # Descriptive upper bound for selection among measured whole-draft waits.
    return [k for k,j in judgments.items() if j['now']['label']!='ok'
            and any(j[a]['label']=='ok' for a in ('wait1','wait2'))]


if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    rows=json.loads((root/'pairs.json').read_text())
    votes=json.loads((root/'judgments.json').read_text())
    stats=compute(rows,votes)
    data=dict(arms=stats,oracle_rescuable=oracle(votes))
    with (root/'results.json').open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(data,indent=2,ensure_ascii=False))

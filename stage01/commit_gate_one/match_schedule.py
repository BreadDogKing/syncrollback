"""One measured control per selective policy. No lexical labels or verdicts are inputs."""
from measure import ARMS,aggregate
from pathlib import Path
import json,hashlib,sys
from statistics import mean


def schedule(rows,arm):
    # Assign a nonadaptive intervention at time zero, in a fixed random order.
    order=sorted(rows,key=lambda k:hashlib.sha256(('gate-one-20261227|'+k).encode()).digest())
    assert all(r[a]['ca'] is not None for r in rows.values() for a in ARMS)
    goal=mean(r[arm]['ca'] for r in rows.values())
    # Intervene on exactly m source events, hold the entire first draft for one or two turns.
    # Match by CA only. A matched cohort is retrospective, not a deployable latency guarantee.
    opts=[]
    for a in ['wait1','wait2']:
        for m in range(len(order)+1):
            chosen={k:a if i<m else 'now' for i,k in enumerate(order)}
            ca=mean(rows[k][v]['ca'] for k,v in chosen.items())
            opts.append((abs(ca-goal),a,m,ca,chosen))
    delta,a,m,ca,chosen=min(opts)
    return dict(goal=goal,actual=ca,difference=ca-goal,m=m,wait=a,selected=chosen)


if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=json.loads((root/'pairs.json').read_bytes())
    result={arm:schedule(rows,arm) for arm in ['gap','la2']}
    with (root/'matches.json').open('x') as f:
        json.dump(result,f,indent=2)
    for a,r in result.items():
        print(a,{k:v for k,v in r.items() if k!='selected'})

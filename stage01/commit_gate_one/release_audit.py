"""Distinguish explicit controller release from the next draft after a nonempty hold."""
from pathlib import Path
from collections import Counter
from statistics import mean
import hashlib
import json
from measure import ARMS, reach, chars

def verified_case(path):
    raw = path.read_bytes()
    matches = [line.split() for line in (path.parent/"log").read_text().splitlines()
               if line.startswith("CASE_DONE "+path.stem+" ")]
    if len(matches) != 1 or len(matches[0]) < 4 or matches[0][3] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Missing, duplicate or mismatched CASE_DONE")
    return json.loads(raw)


def release_rows(raw, meta):
    events={}
    for arm,path in raw["paths"].items():
        nodes=[raw['nodes'][edge['node']] for edge in path]
        held=[i for i,(edge,n) in enumerate(zip(path,nodes,strict=True)) if edge['k']<len(n['ids'])]
        if not held:
            continue
        first=held[0]
        release=held[-1]+1
        if arm=='wait2':
            # At age 1, wait2 stays pending even if the model itself drafts EOS.
            while release<raw['origin']+2 and not nodes[release]['final'] and not nodes[release]['silence']:
                assert not nodes[release]['ids']
                release+=1
        n=nodes[release]
        assert release<=raw['origin']+2 and path[release]['k']==len(n['ids'])
        emitted=next((i for i in range(release,len(nodes)) if chars(path[i]['text'])),None)
        later=None if emitted is None else reach(nodes[emitted],meta['word'])
        events[arm]=dict(first=first,release=release,first_later_text=emitted,age=release-raw['origin'],
                         empty_eos=not n['ids'] and n['stop']=='eos',at_release=reach(n,meta['word']),
                         first_later_reach=later)
    return events


def summarize_events(rows, matches):
    records={}
    for arm in (*ARMS[1:],'fixed_for_gap','fixed_for_la2'):
        jobs=[]
        for key,r in rows.items():
            a=matches[arm[10:]]['selected'][key] if arm.startswith('fixed_for_') else arm
            if a in r:
                jobs.append(r[a])
        records[arm]=dict(n=len(jobs),age2=sum(x['age']==2 for x in jobs),
                          empty=sum(x['empty_eos'] for x in jobs),
                          no_later_text=sum(x['first_later_text'] is None for x in jobs))
        for field in ('at_release','first_later_reach'):
            records[arm][field]={k:sum(bool(x[field] and x[field][k]) for x in jobs)
                                 for k in ('kv','mapped','query','positive','peak')}
    return records


if __name__=='__main__':
    import sys
    root,folder,labels=map(Path,sys.argv[1:])
    meta={i['case']:i for i in map(json.loads,labels.open())}
    cases = {}
    for p in root.glob('rank_*/T*.json'):
        if p.stem in cases:
            raise ValueError("Duplicate case")
        cases[p.stem] = release_rows(verified_case(p), meta[p.stem])
    assert set(cases)==set(meta)
    stats=summarize_events(cases,json.loads((folder/'matches.json').read_bytes()))
    for key,m in stats.items():print(key,m)
    with (folder/'release.json').open('x') as f:
        json.dump(dict(arms=stats,detail=cases),f,indent=2)

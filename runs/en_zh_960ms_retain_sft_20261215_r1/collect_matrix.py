"""Use previously verified rows and audit every new receipt before scoring."""
from pathlib import Path
import json, sys, random
from collections import defaultdict
from stage01.c2_translation import audit_translation, audit_repeated_pair, fixed_schedule

root=Path(__file__).resolve().parent
dev=root.parent/'en_zh_960ms_c2_translation_20261215_r1'
def read(path):
    return list(map(json.loads,path.open()))
def save(path,items):
    with (root/path).open('x') as f:
        for row in items:
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
data=read(dev/'locked/manifest.jsonl')
refs={r['id']:r for r in data}
def collect(tag):
    orig=tag.startswith('original')
    out=root/tag/'npu_run'
    assert 'COMPLETE '+tag.split('_')[0] in (out/'run.log').read_text()
    plans=json.loads((out/'schedule.json').read_text())
    rows=[r for pattern in ['first*.jsonl','last*.jsonl'] for path in sorted(out.glob(pattern)) for r in read(path)]
    if orig:
        rows+=read(dev/'verified.jsonl')
        prior=json.loads((dev/'translate_r2/npu_run/schedule.json').read_text())
        for g in plans: plans[g].update(prior[g])
    lookup={(r['id'],r['arm']):r for r in rows}
    assert len(rows)==len(lookup)
    result=[]
    for group in ('natural','hard'):
        records=[r for r in data if r['group']==group]
        subset=plans[group]
        n=sum(len(r['cuts']) for r in records)
        assert len(records)==30
        extra=0
        for rec in records:
            uid=rec['id']
            extra+=audit_repeated_pair(rec,lookup[uid,'c2']['turns'],lookup[uid,'repeat']['turns'])
        print(tag,group,n,'KV',extra)
        totals={}
        for arm in ('zero','c2','repeat','tight','mfa',*subset):
            receipts={}
            for rec in records:
                uid=rec['id']
                r=lookup.pop((uid,arm))
                assert r['group']==group and r['instance']['index']==uid
                assert r['instance']['prediction']==''.join(t['accepted_text'] for t in r['turns']).strip()
                ledger=audit_translation(rec,r['turns'],arm,subset.get(arm,{}).get(uid))
                assert ledger==r['ledger']
                receipts[uid]=ledger['total']
                result.append(r)
            totals[arm]=receipts
            print(arm,sum(receipts.values()))
        assert ('fixed_mfa' in subset)==(abs(sum(totals['mfa'].values())-extra)>n)
        for fixed,target in [('fixed','c2'),('fixed_tight','tight'),('fixed_mfa','mfa')]:
            if fixed=='fixed_mfa' and fixed not in subset: continue
            assert subset[fixed]==fixed_schedule(records,totals[target])
            assert sum(totals[fixed].values())==sum(totals[target].values())
    assert not lookup
    save(tag+'_verified.jsonl',result)
    return result

def prepare():
    old=read(root/'original_r1_verified.jsonl')
    new=read(root/'adapted_r1_verified.jsonl')
    items=defaultdict(list)
    scores=[]
    for base,rows in [('old',old),('new',new)]:
        for r in rows:
            uid=r['id']
            items[uid,tuple(t['accepted_text'] for t in r['turns'])].append([base,r['arm']])
            rec=refs[uid]
            scores.append(dict(id=base+':'+r['arm']+':'+uid,src=rec['source_text'],mt=r['instance']['prediction'],ref=rec['target_text']))
    save('xl_input.jsonl',scores)
    rng=random.Random(20261215)
    codes=list(items)
    rng.shuffle(codes)
    forms=[]
    key=[]
    for i,(uid,commits) in enumerate(codes):
        rec=refs[uid]
        code=f'R{i:04}'
        key.append(dict(id=uid,code=code,arms=items[uid,commits]))
        forms.append(dict(code=code,src=rec['source_text'],ref=rec['target_text'],commits=commits,
                          words=[dict(index=x['word'],label=rec['labels'][x['word']],observe=x['observe']+1)
                                 for x in rec['targets']],ratings=[],repeat=None,notes=''))
    save('matrix_blind.jsonl',forms)
    save('matrix_key.jsonl',key)
if __name__=='__main__':
    collect(sys.argv[1])
    if sys.argv[1].startswith('adapted'): prepare()

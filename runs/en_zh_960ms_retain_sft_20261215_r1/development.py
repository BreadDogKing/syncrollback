"""Recompute frozen paired contrasts and prepare a private targeted second read."""
import json, random
from pathlib import Path
from collections import Counter, defaultdict
from stage01.c2_semantics import paired

root=Path(__file__).resolve().parent
dev=root.parent/'en_zh_960ms_c2_translation_20261215_r1'
def rows(name):
    return list(map(json.loads,(dev/name).open()))
def save(name,data):
    with (root/name).open('x') as f:
        for x in data:
            print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=f)
panel=rows('word_panel.jsonl')
table={(r['id'],r['arm']):r for r in rows('verified.jsonl')}
refs={r['id']:r for r in rows('locked/manifest.jsonl')}
prior=json.loads((dev/'paired.json').read_text())
forms={r['code']:r for r in rows('blind_forms.jsonl')}
rng=random.Random(20261215)
arms=('c2','zero','fixed')
keys=('timely','final','wrong','double')
diff=[]
identical=[]
comparisons=[]
risk=defaultdict(Counter)
silence=defaultdict(Counter)
turns=[]
for (uid,arm),r in table.items():
    group=r['group']
    chain=0
    for i,t in enumerate(r['turns']):
        previous=r['turns'][i-1] if i else None
        old=t['actual_resubmitted_old_frames']
        new=t['planned_retain_frames']
        s,k=t['adapted_valid_frames'],t['committed_audio_frames']
        assert k==s-new and old==(previous['planned_retain_frames'] if i else 0)
        assert t['immediate_eos_wait']==(t['stop_reason']=='eos' and not t['raw_draft_tokens'])
        wait=t['immediate_eos_wait']
        chain=chain+1 if wait else 0
        kind='first' if i==0 else 'short' if t['end_sample']-t['new_start_sample']<15360 else 'final' if t['is_final_turn'] else 'middle'
        entry=dict(id=uid,group=group,arm=arm,i=i,kind=kind,carry=old,retain=new,delta=new-old,S=s,K=k,eos=wait,chain=chain,
                   previous_tokens=previous['accepted_tokens'] if previous else None)
        turns.append(entry)
        cat='first'
        if i:
            delta=old-previous['actual_resubmitted_old_frames']
            cat=('empty' if not previous['accepted_tokens'] else '1-5' if previous['accepted_tokens']<=5 else '6+')+('/up' if delta>0 else '/down' if delta<0 else '/flat')
        words=[x['judgments'][arm] for x in panel if x['id']==uid and x['edge']=='strict' and x['observe']==i and x['judgments'][arm]['known']]
        risk[group,arm,kind,cat].update(n=1,wait=int(wait),consecutive=int(chain>=2),words=len(words),
            recovered=sum(x['late'] and x['final'] for x in words),missing=sum(not x['final'] and x['wrong'] is None for x in words))
    if arm=='c2':
        edges=[a for pair in refs[uid]['word_intervals'] for a in pair]
        for i,cut in enumerate(r['ledger']['cuts']):
            if cut['category']!='silence': continue
            near=min(abs(a-cut['cut']) for a in edges)<=960
            n=cut['received']
            silence[group,'near' if near else 'deep'].update(n=1,held=int(n>0),waste=n,
                later_double=sum(n>0 and (x['judgments'][arm]['double'] or 0)>i for x in panel if x['id']==uid))
for group in ('natural','hard'):
    strict=[x for x in panel if x['group']==group and x['edge']=='strict']
    for control in arms[1:]:
        for outcome in ('timely','final'):
            q=paired(strict,control=control,outcome=outcome,bootstrap=True)
            if control=='fixed': assert q==prior[group]['strict'][outcome]
            print(group,control,outcome,{k:v for k,v in q.items() if k!='by_talk'})
            comparisons.append(dict(group=group,control=control,outcome=outcome,**q))
    for x in (r for r in panel if r['group']==group):
        uid=x['id']
        js=x['judgments']
        reasons={a:[k for k in (*keys,'known') if js[a][k]!=js['c2'][k]] for a in arms[1:]}
        same_text=False
        early=[]
        for a in arms[1:]:
            l,r=[forms[x['codes'][b]]['commits'] for b in ('c2',a)]
            same_text |= l!=r and ''.join(l)==''.join(r)
            if l[:x['first']+1] != r[:x['first']+1]:
                early.append(a)
        item=dict(id=uid,word=x['word'],group=group,edge=x['edge'],reasons=reasons,pre_relisten=early,
                  priority=x['codes']['c2'] in ('36c','20c') or same_text, codes={a:x['codes'][a] for a in arms})
        (diff if any(reasons.values()) else identical).append(item)
print('DISAGREE',len(diff),Counter((x['group'],x['edge']) for x in diff))
print('RISK',silence)
selected=diff+[x for x in identical if x['priority']]
for g in ('natural','hard'):
    selected+=rng.sample([x for x in identical if x['group']==g and not x['priority'] and x['edge']=='strict'],5)
references=defaultdict(set)
for x in selected:
    for code in x['codes'].values():
        references[code].add(x['word'])
codes=sorted(references)
rng.shuffle(codes)
blind=[]
private=[]
for i,code in enumerate(codes):
    form=forms[code]
    assert not form['ratings']
    blind.append(dict(form,code=f'B{i:03}',words=[w for w in form['words'] if w['index'] in references[code]]))
    private.append(dict(code=f'B{i:03}',source=code))
assert len(set((x['id'],x['word']) for x in selected))==len(selected)
print('SELECTED',len(selected),'FORMS',len(blind))
save('blind_read.jsonl',blind)
save('private_key.jsonl',private)
save('target_selection.jsonl',selected)
save('contrasts.jsonl',comparisons)
save('risk.jsonl',[dict(group=g,arm=a,kind=k,previous=cat,**v) for (g,a,k,cat),v in risk.items()])
save('turns.jsonl',turns)

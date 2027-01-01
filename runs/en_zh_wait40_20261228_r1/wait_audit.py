"""Audit EOS overrides and lexical stalls. Raw text and IDs stay controlled."""
from receipts import *
from itertools import groupby
import numpy as np


def lexical(text):
    return any(c.isalnum() for c in text)


def streak(rows, missing):
    return max((len(list(seq)) for empty, seq in groupby(rows,missing) if empty),default=0)


def stats(seq):
    nf=seq[:-1]
    visible=[t for t in seq if lexical(t['accepted_text'])]
    arrivals=[0]+[t['chunk_end_ms'] for t in visible]
    return dict(
        empty_run=streak(nf,lambda t: not t['accepted_ids']),
        lexical_run=streak(nf,lambda t: not lexical(t['accepted_text'])),
        lexical_empty=sum(not lexical(t['accepted_text']) for t in nf),
        max_gap_ms=max(np.diff(arrivals),default=0),
        tail_without_text_ms=seq[-1]['chunk_end_ms']-arrivals[-1],
        peak=max(t['R_frames'] for t in seq),
        old_frames=sum(t['actual_resubmitted_old_frames'] for t in seq),
        truncated=sum(bool(t['truncated_suffix']) for t in nf),
        tokens=sum(len(t['accepted_ids']) for t in seq),
        non_eos=sum(t['stop_reason']!='eos' for t in seq),
        capped=sum(t['stop_reason']=='max_tokens' for t in nf),
        overrides=sum(t.get('initial_stop_overridden',False) for t in nf),
        eligible=sum(t.get('recovery_enabled',False) for t in nf),
        no_content_overrides=sum(t.get('initial_stop_overridden',False) and not lexical(t['accepted_text']) for t in nf))


def aggregate(allrows):
    return dict(talks=len(allrows),peak=max(r['peak'] for r in allrows),
        longest_run=max(r['empty_run'] for r in allrows),
        longest_lexical_run=max(r['lexical_run'] for r in allrows),
        worst_inter_emission_ms=max(r['max_gap_ms'] for r in allrows),
        worst_trailing_ms=max(r['tail_without_text_ms'] for r in allrows),
        lexical_stalls_3=sum(r['lexical_run']>=3 for r in allrows),
        lexical_stalls_5=sum(r['lexical_run']>=5 for r in allrows),
        stalls_3=sum(r['empty_run']>=3 for r in allrows),
        stalls_5=sum(r['empty_run']>=5 for r in allrows),
        stalls_10=sum(r['empty_run']>=10 for r in allrows),
        **{k:sum(r[k] for r in allrows) for k in ['lexical_empty','overrides','eligible','no_content_overrides','truncated','capped','non_eos','old_frames']})


def get(root,a):
    res=defaultdict(list)
    path=root/a/'turn_audit.jsonl'
    if path.exists():
        with path.open() as f:
            for line in f:
                if not line.endswith('\n'): break
                t=json.loads(line)
                res[t['utt_id']].append(t)
    return res


def run():
    all_stats={}
    overrides=[]
    for a in arms:
        after=get(OUT,a)
        before=get(UNBOUNDED/'r1/npu_run',a)
        if '--save' in sys.argv: assert list(after)==list(before)==ids
        new,old=[],[]
        changed=0
        for k,s in after.items():
            if not s[-1]['is_final_turn']:continue
            b=before[k]
            assert len(s)==len(b)
            new.append(stats(s)); old.append(stats(b))
            wait=0
            intervened=False
            for i,t in enumerate(s):
                if a!=legacy:
                    assert wait==t['empty_streak_before']
                    assert t['recovery_enabled']==(not t['is_final_turn'] and wait>=2 and t['recent_active_frames']>=8)
                if t.get('initial_stop_overridden'):
                    if not intervened: assert b[i]['immediate_eos_wait']
                    intervened=True
                    overrides.append(dict(arm=a,ordinal=ids.index(k),turn=i,active=t['recent_active_frames'],
                        stop=t['first_step_stop_prob'],history=''.join(q['accepted_text'] for q in s[:i])[-18:],
                        accepted=t['accepted_text'],raw=t['raw_draft_text'],ref=items[k]['target_text']))
                if not intervened:
                    assert b[i]['raw_draft_ids']==t['raw_draft_ids'] and b[i]['R_frames']==t['R_frames'],(a,k,i)
                wait=0 if lexical(t['accepted_text']) else wait+1
            changed+=int(intervened)
        if new:
            x,y=aggregate(old),aggregate(new)
            all_stats[a]=dict(before=x,after=y,affected_talks=changed)
            print(a,len(new),'longest',x['longest_run'],y['longest_run'],'lexical',x['longest_lexical_run'],y['longest_lexical_run'],'events',y['overrides'],'no_content',y['no_content_overrides'],'caps',y['capped'])
    if '--show' in sys.argv:
        for r in overrides:print(r['arm'],r['ordinal'],r['turn'],r['history'],r['accepted'][:45])
    if '--save' in sys.argv:
        assert all(x['after']['talks']==40 for x in all_stats.values())
        save(ROOT/'results/wait.json',all_stats)
        save(ROOT/'private_overrides.json',overrides)
if __name__=='__main__':run()

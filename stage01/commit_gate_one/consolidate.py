"""Create a public-safe aggregate from locked judgments and measured paths."""
from pathlib import Path
import json,sys,hashlib
from statistics import mean
from measure import ARMS, aggregate
from outcomes import paired

def read(p):
    return json.loads(p.read_bytes())


def report(folder):
    rows=read(folder/'pairs.json')
    metrics=read(folder/'results.json')
    votes=read(folder/'judgments.json')
    release=read(folder/'release.json')['arms']
    matches=read(folder/'matches.json')
    for goal,choice in matches.items():
        key='fixed_for_'+goal
        for case,label in choice['selected'].items():
            rows[case][key]=rows[case][label]
            votes[case][key]=votes[case][label]
    records={}
    for arm in [*ARMS,'fixed_for_gap','fixed_for_la2']:
        item=aggregate(rows,arm)
        # The earlier observation is retained as a separate, explicitly named clock.
        item['first_draft_after_last_nonempty_hold']=dict(reach=item.pop('reach'),empty=item.pop('empty_release'))
        item['controller_release']=release.get(arm)
        item['withheld_nonempty_turns']=item.pop('wait_slots')
        score=[paired(r['now']['label'],r[arm]['label']) for r in votes.values()]
        item.update(rescues=score.count(1),losses=score.count(-1),net=sum(score),net_rate=mean(score),
                    new_omission=sum(v['now']['label']=='ok' and v[arm]['label']=='omit' for v in votes.values()),
                    new_wrong=sum(v['now']['label']=='ok' and v[arm]['label']=='wrong' for v in votes.values()),
                    new_double=sum(v['now']['label']=='ok' and v[arm]['label']=='double' for v in votes.values()),
                    correct_held=sum(j[arm]['good'] for j in votes.values()),
                    correct_suffix=sum(j[arm]['suffix'] for j in votes.values()),
                    suffix_cases=sum(j[arm]['suffix']>0 for j in votes.values()))
        if arm in ARMS:
            item['ci95']=metrics['arms'][arm]['ci95']
            assert metrics['arms'][arm]['net']==item['net']
        if arm in matches:
            item['same_mean_latency_expectation']=metrics['arms'][arm]['matched_fixed']
        if arm.startswith('fixed_for_'):
            item['measured_schedule']={k:v for k,v in matches[arm[10:]].items() if k!='selected'}
        records[arm]=item
    return dict(source='Reused En-Zh dev32, 30 valid talks. One source-clock fork. No training.',
                clocks='OmniSTEval CA-LAAL ms and pooled path compute / speech. Shared execution times charged per path.',
                speech_seconds=sum(r['now']['speech'] for r in rows.values()),
                counts=read(folder/'mechanical.json')['counts'],gap_check=read(folder/'gap_check.json')['counts'],
                oracle_whole_draft_cases=len(metrics['oracle_rescuable']),arms=records)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    with open(sys.argv[2],'x') as f:
        json.dump(report(folder),f,indent=2,allow_nan=False)
        f.write('\n')

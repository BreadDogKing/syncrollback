"""Fill missing original arms or run the complete retained-model matrix."""
import json
from pathlib import Path
import sys
sys.modules.setdefault("bitsandbytes", None)
from acoustic import read, pcm
from translate import allocate, wait, write, CPUDetector, OPTIONS, load_model
from stage01.c2_translation import audit_translation, audit_repeated_pair, fixed_schedule
from stage01.run_stage1_streaming import stream_single_utterance

def compare(root,out,rank,world,new):
    dev=root.parent/'en_zh_960ms_c2_translation_20261215_r1'
    data=read(dev/'locked/manifest.jsonl')
    original={x['id']:x for x in read(dev/'verified.jsonl') if x['arm']=='c2'}
    assignment=allocate(data,world)
    work=[r for r in data if assignment[r['id']]==rank]
    if new:
        import bench, hashlib
        checkpoint=Path((out.parent/'checkpoint_path').read_text().strip())
        bench.CHECKPOINT=checkpoint
        bench.SHA=hashlib.sha256((checkpoint/'checkpoint.json').read_bytes()).hexdigest()
    model=load_model(rank)
    probe=CPUDetector(root.parent/'en_zh_960ms_3track_20261214_r1/train_r1/npu_run/C2.pt')
    stream_single_utterance(model,pcm(work[0])[:24000],utt_id='warm',policy='probe_only',probe=probe,**OPTIONS)

    def decode(rec,arm,f,quotas=None):
        policy={'mfa':'mfa_word_holdback','c2':'probe_only','repeat':'repeated_input_c2',
                'tight':'probe_only','zero':'no_retain'}.get(arm,'fixed_holdback')
        inst,turns=stream_single_utterance(
            model,pcm(rec),utt_id=rec['id'],policy=policy,probe=probe if arm in ('tight','repeat','c2') else None,
            probe_trigger=.99 if arm=='tight' else .5, word_intervals=rec['word_intervals'] if arm=='mfa' else None,
            fixed_quotas=quotas,**OPTIONS)
        ledger=audit_translation(rec,turns,arm,quotas)
        row=dict(id=rec['id'],arm=arm,group=rec['group'],rank=rank,turns=turns,instance=inst,ledger=ledger)
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
        print('DONE',arm,rec['group'],ledger['total'])
        return row

    with (out/f'first{rank}.jsonl').open('x',buffering=1) as f:
        for i,rec in enumerate(work):
            arms=['repeat','tight']+(['c2','mfa','zero'] if new else [])
            if (rank+i)%2: arms.reverse()
            rows={a:decode(rec,a,f) for a in arms}
            delayed=rows['c2'] if new else original[rec['id']]
            print('EXTRA_KV',audit_repeated_pair(rec,delayed['turns'],rows['repeat']['turns']))
    (out/f'ready{rank}').touch(exist_ok=False)
    if rank==0:
        wait(out,[f'ready{k}' for k in range(world)])
        first=[r for k in range(world) for r in read(out/f'first{k}.jsonl')]
        schedules={}
        for group in ('natural','hard'):
            records=[r for r in data if r['group']==group]
            def totals(arm):
                return {r['id']:r['ledger']['total'] for r in first if r['group']==group and r['arm']==arm}
            target={'fixed_tight':fixed_schedule(records,totals('tight'))}
            if new:
                target['fixed']=fixed_schedule(records,totals('c2'))
                if abs(sum(totals('mfa').values())-sum(totals('c2').values()))>sum(len(r['cuts']) for r in records):
                    target['fixed_mfa']=fixed_schedule(records,totals('mfa'))
            schedules[group]=target
        write(out/'schedule.json',schedules)
        (out/'scheduled').touch(exist_ok=False)
    wait(out,['scheduled'])
    schedules=json.loads((out/'schedule.json').read_text())
    with (out/f'last{rank}.jsonl').open('x',buffering=1) as f:
        for rec in work:
            for arm,quotas in schedules[rec['group']].items():
                decode(rec,arm,f,quotas[rec['id']])

if __name__=='__main__':
    root,out=map(Path,sys.argv[1:3])
    try:
        compare(root,out,int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]=='adapted')
    except BaseException:
        (out/f'failed{sys.argv[3]}').touch()
        raise

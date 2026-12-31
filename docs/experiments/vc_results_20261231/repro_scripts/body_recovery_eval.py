from common import *
from submit import submit
import csv,math,subprocess,fcntl,time,traceback
from collections import defaultdict,Counter
from statistics import mean
import numpy as np
sys.path.insert(0,str(CODE))
from stage01.k6_scores import grouped_scores
sys.path.insert(0,str(EVAL))
from reference_atoms import load_reference_atoms
from score_session_comet import build_alignment_comet_inputs
from score_vecalign_laal import score_session,AlignmentGroup,_score_latency
from sacrebleu.metrics import BLEU,CHRF

def clean(s):return ''.join(s.split())
def avg(v):
    xs=[x for x in v if x is not None]
    return mean(xs) if xs else None

def max_nonbody_streak(turns):
    cur=mx=0
    for t in turns:
        if not any(c.isalnum() for c in t['accepted_text']):
            cur+=1;mx=max(mx,cur)
        else:cur=0
    return mx

def find_case(filename):
    for j in JOBS:
        for p in (ROOT/'decode'/j).glob(f'rank*/{filename}'):
            d=read(p.parent/'done.json')
            check(d['outputs'][p.name]==sha(p),'case sha mismatch')
            return read(p)
    raise FileNotFoundError(filename)

def parallel_align_acl(split_dir):
    inst_rows=lines(split_dir/'instances.log')
    shards=split_dir/'shards';shards.mkdir()
    procs=[];sdirs=[]
    for w,row in enumerate(inst_rows):
        sd=shards/f's{w}';sd.mkdir()
        (sd/'reference.tsv').symlink_to(split_dir/'reference.tsv')
        jsonl(sd/'instances.log',[row])
        log=(sd/'align.log').open('x')
        p=subprocess.Popen(['bash','align.sh',str(sd.relative_to(ROOT))],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        procs.append((w,sd,p,log));sdirs.append(sd)
    for w,sd,p,log in procs:
        rc=p.wait();log.close()
        check(rc==0,f'align shard {w} failed {rc}')
    ordered=[];types=Counter();base_meta=None
    for sd in sdirs:
        m=read(sd/'aligned.jsonl.manifest.json')
        if base_meta is None:base_meta=m
        recs=lines(sd/'aligned.jsonl')
        ordered.extend(recs)
        for r in recs:types[r['alignment_type']]+=1
    jsonl(split_dir/'aligned.jsonl',ordered)
    save(split_dir/'aligned.jsonl.manifest.json',dict(base_meta,
        input=str(split_dir/'instances.log'),input_sha256=sha(split_dir/'instances.log'),
        session_count=len(inst_rows),alignment_group_count=len(ordered),alignment_type_counts=dict(types)))

def build_and_submit_score():
    refs=read(ROOT/'refs/acl60_dev.json')
    bench=read(ROOT/'bench.json')
    talks=[r for r in read(ROOT/'fork_audio.json') if r['split']=='acl60_dev']
    comet_all=[]
    for arm in JOBS:
        d=ROOT/'group'/arm;d.mkdir()
        (d/'reference.tsv').symlink_to(ROOT/'refs/acl60_dev.tsv')
        rows=[]
        for t in sorted(talks,key=lambda x:x['index']):
            c=find_case(f"acl60_dev_{t['index']}_{arm}.json")
            inst=c['instance'];turns=c['turns'];events=c['events']
            times=[0.];wall=[0.];compute=0.;elapsed=[];pos=0;finish=0.
            for turn in turns:
                compute+=turn['turn_compute_ms']
                finish=max(finish,turn['chunk_end_ms'])+turn['turn_compute_ms']
                for ch in clean(turn['accepted_text']):
                    if ch.isalnum():times.append(inst['delays'][pos]);wall.append(inst['elapsed'][pos])
                    elapsed.append(inst['delays'][pos]+compute);pos+=1
            def gap(ts,end):
                ts=ts+[max(ts[-1],end)]
                return max(b-a for a,b in zip(ts,ts[1:]))
            rows.append(dict(source=[t['uid']+'.wav'],index=t['index'],reference=refs[t['uid']],
                prediction=inst['prediction'],source_length=inst['source_length'],delays=inst['delays'],
                elapsed=elapsed,wall=inst['elapsed'],stream_finished=True,turns=len(turns),ms=compute,
                old=sum(x['actual_resubmitted_old_frames'] for x in turns),
                empty_turns=sum(not x['accepted_ids'] for x in turns),
                overridden=sum(bool(x.get('initial_stop_overridden')) for x in turns),
                max_streak=max_nonbody_streak(turns),
                trims=sum(bool(x[1]) for x in events),
                max_gap_ms=gap(times,inst['source_length']),max_wall_gap_ms=gap(wall,finish)))
        jsonl(d/'instances.log',rows)
        parallel_align_acl(d)
        sc_rows=build_alignment_comet_inputs(d/'instances.log',d/'aligned.jsonl',d/'reference.tsv')
        jsonl(d/'comet.jsonl',sc_rows)
        comet_all.extend(dict(r,id=f'{arm}/acl60_dev/'+r['id']) for r in sc_rows)

    # Also pack 40 clips for oo500_br24, co500_br24, co500_base (fixed 1-1 clip reference, matching clips.csv & strata)
    for clip_arm in ['oo500_br24','co500_br24','co500_base']:
        for i,b in enumerate(bench):
            c=find_case(f'clip_{i}_{clip_arm}.json')
            mt=c['instance']['prediction']
            comet_all.append(dict(id=f'{clip_arm}/clip/{i}',src=b['source_text'].strip(),mt=mt,ref=b['target_text'].strip()))

    job=ROOT/'scores/dev_br';job.mkdir()
    comet_all.sort(key=lambda r:(len(r['src'])+len(r['ref'])+len(r['mt']),r['id']))
    for i in range(4):jsonl(job/f'input{i}.jsonl',comet_all[i::4])
    save(job/'groups.json',dict(count=len(comet_all),hashes={p.name:sha(p) for p in job.glob('input*.jsonl')}))
    files=['score.sh','score.py','fingerprint.py','xl.sha256','xxl.sha256']+['scores/dev_br/'+s for s in ['groups.json']+[f'input{i}.jsonl' for i in range(4)]]
    with (job/'pins').open('x') as fp:subprocess.run(['sha256sum',*files],cwd=ROOT,stdout=fp,check=True)
    submit('score_dev_br',['bash',str(ROOT/'score.sh'),'scores/dev_br',sha(job/'pins')])

def summarize_all():
    job=ROOT/'scores/dev_br'
    pred={}
    for m in ('xl','xxl'):
        pred[m]={}
        for i in range(4):pred[m].update(read(job/f'{m}{i}/scores.json'))

    # 1) acl60_dev full metrics + paired comparisons vs a18_open_500_c2 and dev_co500
    acl_out={}
    by_talk={}
    for arm in JOBS:
        folder=ROOT/'group'/arm
        inst=lines(folder/'instances.log')
        records=lines(folder/'aligned.jsonl')
        atoms=load_reference_atoms(folder/'reference.tsv')
        aligned=defaultdict(list)
        for r in records:aligned[r['session_id']].append(AlignmentGroup.from_dict(r))
        hyp=[];ref=[];events=[];counters=Counter()
        for x in inst:
            key=Path(x['source'][0]).stem;gs=aligned[key]
            res=score_session(x,gs,atoms[key],'char')
            for g,detail in zip(gs,res.groups,strict=True):
                hyp.append(''.join(g.prediction_sentences));ref.append(''.join(g.reference_sentences))
                if detail['status']=='scored':
                    start=detail['group_start_ms']
                    wall=[max(w-start,0.) for w in x['wall'][detail['delay_start']:detail['delay_end']]]
                    detail['ca_wall']=_score_latency(''.join(atoms[key][i].text for i in g.reference_sentence_ids),
                        detail['source_length_ms'],detail['local_delays'],wall,'char')[-1]
                    events.append(detail)
            for q in ['turns','old','empty_turns','overridden','ms','trims']:counters[q]+=x.get(q,0)
        comet_rows=lines(folder/'comet.jsonl')
        types=Counter(x['alignment_type'] for x in records)
        g_rows=[];by_talk[arm]={Path(x['source'][0]).stem:{} for x in inst}
        for x in comet_rows:
            uid=x['id'].rsplit('_alignment_',1)[0]
            xl_s=100.*pred['xl'][f'{arm}/acl60_dev/'+x['id']]['score']
            xxl_s=100.*pred['xxl'][f'{arm}/acl60_dev/'+x['id']]['score']
            g_rows.append(dict(ref=x['ref'],mt=x['mt'],xl=xl_s,xxl=xxl_s))
            by_talk[arm][uid].setdefault('xl',[]).append(xl_s)
            by_talk[arm][uid].setdefault('xxl',[]).append(xxl_s)
        gs_summary=grouped_scores(g_rows)
        acl_out[arm]=dict(
            bleu=BLEU(tokenize='zh').corpus_score(hyp,[ref]).score,
            chrf=CHRF().corpus_score(hyp,[ref]).score,
            laal_ms=avg(x['laal'] for x in events),
            al_ms=avg(x['al'] for x in events),
            max_gap_ms=max(x['max_gap_ms'] for x in inst),
            max_streak=max(x['max_streak'] for x in inst),
            groups=len(records),
            types=dict(types),
            **counters,
            **gs_summary,
        )

    # Paired bootstrap vs prior baselines on acl60_dev
    ft0=RUNS/'en_zh_fulltalk_vecalign_20261229_r1'
    ftd=RUNS/'en_zh_fulltalk_addendum_20261230_r1_dev'
    paired={}
    for arm,base_dir,base_arm in [('oo500_br24',ft0,'a18_open_500_c2'),('co500_br24',ftd,'dev_co500')]:
        bfin=read(base_dir/'scores'/base_arm/'final.json')
        bm=bfin['metrics']['acl60_dev'];bbt=bfin['by_talk']['acl60_dev']
        ids=sorted(bbt)
        draws=np.random.default_rng(20261229).integers(len(ids),size=(10000,len(ids)))
        ci={}
        def ratio_ci(u_num,u_den,v_num,v_den):
            diff=u_num[draws].sum(1)/u_den[draws].sum(1)-v_num[draws].sum(1)/v_den[draws].sum(1)
            return np.quantile(diff,[.025,.975]).tolist()
        for m in ('xl','xxl'):
            u_raw=np.array([sum(by_talk[arm][k][m]) for k in ids]);u_cnt=np.array([len(by_talk[arm][k][m]) for k in ids])
            v_raw=np.array([sum(bbt[k][m]) for k in ids]);v_cnt=np.array([len(bbt[k][m]) for k in ids])
            raw_ci=ratio_ci(u_raw,u_cnt,v_raw,v_cnt)
            ci[m+'_paired_95']=raw_ci
            ci[m+'_raw_paired_95']=raw_ci
            if f'{m}_zero_sum' in by_talk[arm][ids[0]]:
                ci[m+'_empty_zero_paired_95']=ratio_ci(
                    np.array([by_talk[arm][k][f'{m}_zero_sum'] for k in ids]),u_cnt,
                    np.array([bbt[k][f'{m}_zero_sum'] for k in ids]),v_cnt)
            if f'{m}_nb0_rw_num' in by_talk[arm][ids[0]]:
                ci[m+'_nonbody_zero_ref_weighted_paired_95']=ratio_ci(
                    np.array([by_talk[arm][k][f'{m}_nb0_rw_num'] for k in ids]),np.array([by_talk[arm][k]['ref_chars_total'] for k in ids]),
                    np.array([bbt[k][f'{m}_nb0_rw_num'] for k in ids]),np.array([bbt[k]['ref_chars_total'] for k in ids]))
        if 'laal_sum' in by_talk[arm][ids[0]]:
            ci['laal_ms_paired_95']=ratio_ci(
                np.array([by_talk[arm][k]['laal_sum'] for k in ids]),np.array([by_talk[arm][k]['latency_n'] for k in ids]),
                np.array([bbt[k]['laal_sum'] for k in ids]),np.array([bbt[k]['latency_n'] for k in ids]))
        paired[f'{arm} - {base_arm}']=dict(
            d_bleu=acl_out[arm]['bleu']-bm['bleu'],
            d_laal_ms=acl_out[arm]['laal_ms']-bm['laal_ms'],
            d_max_gap_ms=acl_out[arm]['max_gap_ms']-bm['max_gap_ms'],
            d_empty_turns=acl_out[arm]['empty_turns']-bm['empty_turns'],
            d_hyp_null=acl_out[arm]['hyp_null']-bm['types'].get('hyp-null',0),
            d_xl_raw=acl_out[arm]['xl']-bm['xl'],
            d_xxl_raw=acl_out[arm]['xxl']-bm['xxl'],
            d_xl0=acl_out[arm]['xl_empty_zero']-bm['xl_empty_zero'],
            d_xxl0=acl_out[arm]['xxl_empty_zero']-bm['xxl_empty_zero'],
            d_xl_nb0_rw=acl_out[arm]['xl_nonbody_zero_ref_weighted']-bm['xl_nonbody_zero_ref_weighted'],
            d_xxl_nb0_rw=acl_out[arm]['xxl_nonbody_zero_ref_weighted']-bm['xxl_nonbody_zero_ref_weighted'],
            **ci,
        )

    # 2) 40 dev clips summary
    bench=read(ROOT/'bench.json')
    clips_out={}
    for clip_arm in ['oo500_br24','co500_br24','co500_base']:
        g_rows=[];emp_clips=0;ov_total=0;emp_turns=0
        for i,b in enumerate(bench):
            c=find_case(f'clip_{i}_{clip_arm}.json')
            mt=c['instance']['prediction']
            if not any(ch.isalnum() for ch in mt):emp_clips+=1
            ov_total+=sum(bool(t.get('initial_stop_overridden')) for t in c['turns'])
            emp_turns+=sum(not any(ch.isalnum() for ch in t['accepted_text']) for t in c['turns'])
            g_rows.append(dict(ref=b['target_text'].strip(),mt=mt,
                xl=100.*pred['xl'][f'{clip_arm}/clip/{i}']['score'],
                xxl=100.*pred['xxl'][f'{clip_arm}/clip/{i}']['score']))
        clips_out[clip_arm]=dict(empty_clips=emp_clips,empty_turns=emp_turns,overridden=ov_total,**grouped_scores(g_rows))

    # 3) mustc_dev 3 full talks streak & gap diagnostics (paired against eos_dev_r2 for oo500 and co500_base for co500)
    mustc_out={}
    for m_arm in ['oo500_br24','co500_br24','co500_base']:
        per_talk=[]
        for idx in range(3):
            c=find_case(f'mustc_dev_{idx}_{m_arm}.json')
            inst=c['instance'];turns=c['turns']
            times=[0.];pos=0
            for t in turns:
                for ch in clean(t['accepted_text']):
                    if ch.isalnum():times.append(inst['delays'][pos])
                    pos+=1
            ts=times+[max(times[-1],inst['source_length'])]
            mgap=max(b-a for a,b in zip(ts,ts[1:]))
            per_talk.append(dict(
                uid=c['meta']['uid'],turns=len(turns),
                empty_turns=sum(not any(ch.isalnum() for ch in t['accepted_text']) for t in turns),
                overridden=sum(bool(t.get('initial_stop_overridden')) for t in turns),
                max_nonbody_streak=max_nonbody_streak(turns),
                max_gap_ms=mgap,
                body_chars=sum(ch.isalnum() for ch in inst['prediction']),
            ))
        mustc_out[m_arm]=dict(
            total_turns=sum(x['turns'] for x in per_talk),
            total_empty_turns=sum(x['empty_turns'] for x in per_talk),
            total_overridden=sum(x['overridden'] for x in per_talk),
            max_nonbody_streak=max(x['max_nonbody_streak'] for x in per_talk),
            max_gap_ms=max(x['max_gap_ms'] for x in per_talk),
            total_body_chars=sum(x['body_chars'] for x in per_talk),
            talks=per_talk,
        )
    # Add eos_dev_r2 baseline for oo500_base on mustc_dev
    eos_talks=[]
    for idx,rk in [(0,5),(1,6),(2,7)]:
        ec=read(RUNS/'en_zh_k6_eos_repair_20261230_r2/decode/eos_dev_r2'/f'rank{rk}/case_mustc_dev_{idx}.json')
        inst=ec['inst'];turns=ec['turns']
        times=[0.];pos=0
        for t in turns:
            for ch in clean(t['accepted_text']):
                if ch.isalnum():times.append(inst['delays'][pos])
                pos+=1
        ts=times+[max(times[-1],inst['source_length'])]
        eos_talks.append(dict(
            uid=inst['index'],turns=len(turns),
            empty_turns=sum(not any(ch.isalnum() for ch in t['accepted_text']) for t in turns),
            overridden=0,
            max_nonbody_streak=max_nonbody_streak(turns),
            max_gap_ms=max(b-a for a,b in zip(ts,ts[1:])),
            body_chars=sum(ch.isalnum() for ch in inst['prediction']),
        ))
    mustc_out['oo500_base_from_eos_r2']=dict(
        total_turns=sum(x['turns'] for x in eos_talks),
        total_empty_turns=sum(x['empty_turns'] for x in eos_talks),
        total_overridden=0,
        max_nonbody_streak=max(x['max_nonbody_streak'] for x in eos_talks),
        max_gap_ms=max(x['max_gap_ms'] for x in eos_talks),
        total_body_chars=sum(x['body_chars'] for x in eos_talks),
        talks=eos_talks,
    )

    final_summary=dict(
        config=BR_CFG,
        acl60_dev=acl_out,
        acl60_dev_paired=paired,
        clips_40=clips_out,
        mustc_dev_3=mustc_out,
        completed=now(),
    )
    save(ROOT/'summary.json',final_summary)
    save(ROOT/'complete.json',dict(status='done',time=now()))
    print('DEV_BR_SUMMARY_DONE',now(),flush=True)

def watch():
    lock=(ROOT/'watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            dec_ok=all((ROOT/'decode'/j/'verified').exists() for j in JOBS)
            sc_job=ROOT/'scores/dev_br'
            if dec_ok and not sc_job.exists():
                build_and_submit_score()
            elif (sc_job/'verified').exists() and not (ROOT/'summary.json').exists():
                summarize_all()
                break
            elif (ROOT/'complete.json').exists():
                break
            beat=dict(time=now(),decode={j:(ROOT/'decode'/j/'verified').exists() for j in JOBS},
                      score_submitted=(ROOT/'jobs/score_dev_br/job.json').exists(),
                      score_verified=(sc_job/'verified').exists())
            with (ROOT/'watch.jsonl').open('a') as f:print(json.dumps(beat),file=f)
        except Exception:
            traceback.print_exc()
        time.sleep(25)

if __name__=='__main__':
    watch()

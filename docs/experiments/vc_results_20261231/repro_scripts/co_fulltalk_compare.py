from common import *
import csv,math
from statistics import mean
import numpy as np

def enrich_prior_split(run_dir, arm_name, split):
    fin=read(run_dir/'scores'/arm_name/'final.json')
    m=dict(fin['metrics'][split])
    bt=fin['by_talk'][split]
    if 'xxl_nonbody_zero_ref_weighted' not in m:
        comet_rows=lines(run_dir/'group'/arm_name/split/'comet.jsonl')
        sc={}
        for model in ('xl','xxl'):
            sc[model]={}
            for i in range(4):
                sc[model].update(read(run_dir/'scores'/arm_name/f'{model}{i}/scores.json'))
            nb=[];rw_num=0.;nb_num=0.;den=0
            for x in comet_rows:
                val=100.*sc[model][split+'/'+x['id']]['score']
                hb=any(c.isalnum() for c in x['mt'])
                rl=len(''.join(x['ref'].split()))
                nb.append(val if hb else 0.)
                rw_num+=rl*val;nb_num+=rl*(val if hb else 0.);den+=rl
            m[model+'_nonbody_zero']=mean(nb)
            m[model+'_ref_weighted']=rw_num/den if den else None
            m[model+'_nonbody_zero_ref_weighted']=nb_num/den if den else None
    return m, bt

def load_full_record(name):
    if name in ARMS:
        rec=read(ROOT/'scores'/name/'final.json')
        dev_src=(RUNS/'en_zh_k6_factor_20261230_r1','dev_co250') if name=='a18_co_250_c2' else (RUNS/'en_zh_fulltalk_addendum_20261230_r1_dev','dev_co500')
        dm,dbt=enrich_prior_split(dev_src[0],dev_src[1],'acl60_dev')
        rec['metrics']['acl60_dev']=dm
        rec['by_talk']['acl60_dev']=dbt
        for sp in SPLITS:
            m,_=enrich_prior_split(ROOT,name,sp)
            rec['metrics'][sp].update(m)
        return rec
    src=RUNS/'en_zh_fulltalk_addendum_20261230_r1' if name in ('a18_closed_500_c2','a0_open_500_c2') else RUNS/'en_zh_fulltalk_vecalign_20261229_r1'
    out={'metrics':{},'by_talk':{}}
    for sp in ALL_SPLITS:
        m,bt=enrich_prior_split(src,name,sp)
        out['metrics'][sp]=m;out['by_talk'][sp]=bt
    return out

def comparison(new,old,split):
    a,b=new['metrics'][split],old['metrics'][split]
    keys=('bleu','chrf','xxl','xl','xxl_empty_zero','xl_empty_zero',
          'xxl_nonbody_zero','xl_nonbody_zero','xxl_nonbody_zero_ref_weighted','xl_nonbody_zero_ref_weighted',
          'laal_ms','laal_ca_ms','ca_wall_ms','rtf','max_gap_ms','old')
    out={k:a[k]-b[k] if None not in (a.get(k),b.get(k)) else None for k in keys}
    u,v=[r['by_talk'][split] for r in (new,old)]
    assert set(u)==set(v)
    ids=sorted(u)
    draws=np.random.default_rng(20261229).integers(len(ids),size=(10000,len(ids)))
    for model in ('xl','xxl'):
        def boots(vals):
            sums=np.array([sum(vals[k][model]) for k in ids])
            counts=np.array([len(vals[k][model]) for k in ids])
            return sums[draws].sum(1)/counts[draws].sum(1)
        out[model+'_paired_95']=np.quantile(boots(u)-boots(v),[.025,.975]).tolist()
    return out

def collect():
    refs_needed=['original_r0','original_c2','a18_open_500_c2','a18_closed_500_c2','a0_open_500_c2','a0_closed_250_r0','a0_closed_500_r0']
    arms={k:load_full_record(k) for k in [*ARMS,*refs_needed]}
    pairs=[
        ('a18_co_250_c2','original_r0'),
        ('a18_co_250_c2','original_c2'),
        ('a18_co_250_c2','a0_closed_250_r0'),
        ('a18_co_250_c2','a18_open_500_c2'),
        ('a18_co_250_c2','a0_open_500_c2'),
        ('a18_co_500_c2','original_r0'),
        ('a18_co_500_c2','original_c2'),
        ('a18_co_500_c2','a18_open_500_c2'),
        ('a18_co_500_c2','a18_closed_500_c2'),
        ('a18_co_500_c2','a0_open_500_c2'),
        ('a18_co_500_c2','a0_closed_500_r0'),
        ('a18_co_500_c2','a18_co_250_c2'),
    ]
    delta={f'{k} - {b}':{s:comparison(arms[k],arms[b],s) for s in ALL_SPLITS} for k,b in pairs}
    save(ROOT/'comparisons.json',delta)
    with (ROOT/'summary.csv').open('x') as f:
        sample=arms[ARMS[0]]['metrics']['acl60_test']
        cols=sorted([k for k in sample if k!='coverage'])
        w=csv.DictWriter(f,fieldnames=['arm','split',*cols]);w.writeheader()
        for s in ALL_SPLITS:
            for k in [*ARMS,*refs_needed]:
                w.writerow(dict(arm=k,split=s,**{c:arms[k]['metrics'][s].get(c) for c in cols}))
    return True

if __name__=='__main__':
    collect()

"""Local single-host VC submissions. A durable lock is never reset on timeout."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import traceback

ROOT=Path(os.environ['OPEN_RUN']).resolve()
STEPS=(64,128,250,500)
ORDER=('A18_open','A18_closed','A0_closed','A0_open')
IMAGE=next(s.split('=',1)[1] for s in (ROOT/'config.env').read_text().splitlines() if s.startswith('IMAGE='))
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def read(p):
    return json.loads(p.read_text())
def newfile(p,data):
    with p.open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
def locked():
    gate=read(ROOT/'gate.json')
    assert gate['passed'] and gate['commit']==(ROOT/'commit').read_text().strip()
    for kind in ['train','eval']:
        assert gate[kind]==sha(ROOT/(kind+'.sha256'))
    return gate
def check(arm,step):
    d=ROOT/'train'/arm
    p=d/f'step_{step}.ready'
    rec=read(p)
    ck=d/f'step_{step}'
    meta=read(ck/'checkpoint.json')
    assert rec['step']==meta['optimizer_step']==step
    assert rec['open_empty']==arm.endswith('_open') and rec['max_open_empty_turns']==8
    assert rec['mode']=='fixed'+arm[1:].split('_')[0]
    assert rec['checkpoint']==sha(ck/'checkpoint.json') and rec['files']==meta['files_sha256']
    assert len(rec['files'])==3 and all(sha(ck/k)==v for k,v in rec['files'].items())
    assert rec['order']==sha(ROOT/'order.jsonl')
    return sha(p)
def submit(arm,step=None,dry=False):
    assert arm in ORDER and (step is None or step in STEPS)
    kind='eval' if step else 'train'
    gate=locked() if not dry else {'train':'0'*64,'eval':'0'*64}
    name='oe500-'+arm.replace('_','-').lower()+'-'+(str(step) if step else 'train')+'-'+gate[kind][:9]
    d=ROOT/'submissions'/(arm+('_'+str(step) if step else ''))
    args=['bash',str(ROOT/('evaluate.sh' if step else 'train.sh')),arm]
    if step:
        args.extend([str(step),gate[kind],'0'*64 if dry else check(arm,step)])
    else:
        args.append(gate[kind])
    cmd=['vc','submit','-p',os.environ['VC_PARTITION'],'-i',IMAGE,'-j',name,
         '-n','1','-mt','1','-g','8','-c','160','-m','960g','--nopassenv',
         '--cmd','exec '+shlex.join(args)]
    if dry:return cmd
    try:d.mkdir()
    except FileExistsError:return
    newfile(d/'request.json',dict(command=cmd,time=now(),pin=gate[kind],arm=arm,step=step))
    print(now(),'submitting',name,flush=True)
    with (d/'submit.log').open('x') as out:
        p=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=d,timeout=180)
    ids=set(re.findall(r'job-\d+-[a-zA-Z0-9]+',(d/'submit.log').read_text()))
    if len(ids)!=1 or p.returncode:
        raise RuntimeError('Review submit receipt before any retry: '+str(d))
    job_id=ids.pop()
    newfile(d/'job.json',dict(id=job_id,partition=cmd[3],cards=8,submitted=now()))
    print(now(),name,job_id,flush=True)
    with (d/'initial.vc').open('x') as out:
        subprocess.run(['vc','info','-j',job_id],stdout=out,stderr=subprocess.STDOUT,timeout=60)

def compare(arm,step):
    new=ROOT/'eval'/f'{arm}_{step}'
    if not (new/'complete.json').exists():return
    for baseline in [arm.split('_')[0]+'_closed','A18_closed','A0_closed']:
        path=new/f'vs_{baseline}.json'
        if baseline==arm or path.exists():continue
        old=ROOT/'eval'/f'{baseline}_{step}'
        if not (old/'complete.json').exists():continue
        x,y=[read(d/'dev_scored.json') for d in (old,new)]
        assert x.keys()==y.keys() and len(x)==30
        report={}
        for mode in ['free','wait']:
            def label(rows,k):return rows[k][mode]['label']=='C'
            harm=[k for k in x if label(x,k) and not label(y,k)]
            gain=[k for k in x if not label(x,k) and label(y,k)]
            delta=lambda k:y[k][mode]['longest_gap']-x[k][mode]['longest_gap']
            worst=sorted(x,key=lambda k:(k in harm,delta(k)),reverse=True)[:5]
            report[mode]=dict(gained=gain,lost=harm,net=len(gain)-len(harm),
                worst=[dict(case=k,old=x[k][mode],new=y[k][mode]) for k in worst])
        for policy in ['fixed','adaptive']:
            scores=[read(d/'xl/scores.json') for d in (old,new)]
            xl={k:scores[1][k]['score']-v['score'] for k,v in scores[0].items() if k.startswith(policy+':')}
            assert len(xl)==40
            report[policy]=dict(worst=sorted(xl.items(),key=lambda item:item[1])[:5])
        newfile(path,report)

def watch(arms):
    lock=(ROOT/'watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    locked()
    print(now(),'watch',os.getpid(),arms,flush=True)
    (ROOT/'watch.pid').write_text(str(os.getpid()))
    while True:
        complete=[]
        for step in STEPS:
            for arm in arms:
                key=f'{arm}_{step}'
                ready=ROOT/'train'/arm/f'step_{step}.ready'
                try:
                    if ready.exists() and not (ROOT/'submissions'/key).exists():
                        submit(arm,step)
                    done=ROOT/'eval'/key/'complete.json'
                    if done.exists():
                        compare(arm,step)
                        complete.append(key)
                except Exception:
                    traceback.print_exc()
        heartbeat=ROOT/'heartbeat.json'
        tmp=ROOT/'.heartbeat.tmp'
        tmp.write_text(json.dumps(dict(time=now(),pid=os.getpid(),arms=arms,complete=complete)))
        os.replace(tmp,heartbeat)
        if len(complete)==4*len(arms):
            print(now(),'all evaluations complete',flush=True)
            break
        time.sleep(15)
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','watch','dry'])
    p.add_argument('arms',nargs='+',choices=ORDER)
    args=p.parse_args()
    if args.mode=='dry':
        for arm in args.arms:
            for s in (None,*STEPS):
                print(shlex.join(submit(arm,s,dry=True)))
    elif args.mode=='watch':watch(args.arms)
    else:
        for arm in args.arms:submit(arm)

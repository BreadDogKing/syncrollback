from collections import defaultdict
from pathlib import Path
from statistics import mean
from hashlib import sha256
import sys, json, math

root=Path(__file__).resolve().parent
out=root/sys.argv[1]/'npu_run'
assert 'COMPLETE train' in (out/'run.log').read_text()
old=root.parent/'en_zh_960ms_sft_short_window_20261213_r1'
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def read(path):
    return list(map(json.loads,path.open()))
summary=json.loads((out/'train/training_summary.json').read_text())
assert summary['saved_steps']==[64,128,250,500] and summary['optimizer_steps']==500
assert summary['cosine_end']==1000 and summary['retain_plan_sha256']==digest(root/'plan.jsonl')
plans={r['id']:r['policy'] for r in read(root/'mapping.jsonl')}
hist=defaultdict(list)
for rank in range(8):
    path=f'train/rank_{rank}.jsonl'
    original=read(old/'npu_run'/path)[:2000]
    actual=read(out/path)
    assert len(actual)==2000
    for a,b in zip(actual,original,strict=True):
        assert all(a.get(k)==b.get(k) for k in ('id','step','epoch','microbatch','learning_rate'))
        assert plans[a['id']]==a['policy'] and math.isfinite(a['loss'])
        hist[a['step']].append((a,b))
assert len(hist)==500
with (root/'curve.jsonl').open('x') as f:
    for step,items in sorted(hist.items()):
        assert len(items)==32
        row=dict(step=step,loss=mean(a['loss'] for a,b in items),original=mean(b['loss'] for a,b in items),
                 lr=items[-1][0]['learning_rate'],peak=max(a['peak_bytes'] for a,b in items),
                 grad_norm=mean(a['grad_norm'] for a,b in items if 'grad_norm' in a))
        print(json.dumps(row,allow_nan=False),file=f)
        if step in (1,64,128,250,500): print(row)
files=[]
for step in (64,128,250,500):
    ckpt=out/f'train/step_{step}'
    meta=json.loads((ckpt/'checkpoint.json').read_text())
    assert meta['train_manifest_sha256']==digest(old/'train.jsonl') and meta['optimizer_step']==step
    assert set(meta['files_sha256'])=={'lora/adapter_config.json','lora/adapter_model.safetensors','speech_adapter.safetensors'}
    files.append(ckpt/'checkpoint.json')
    for name,value in meta['files_sha256'].items():
        assert value==digest(ckpt/name)
        files.append(ckpt/name)
with (root/'checkpoint_path').open('x') as f: print(ckpt,file=f)
with (root/'checkpoints.sha256').open('x') as f:
    for path in [*files,root/'checkpoint_path',root/'curve.jsonl']:
        print(digest(path),path,sep='  ',file=f)
print('TRAIN_500_CHECKED')

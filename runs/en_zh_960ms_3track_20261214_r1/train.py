"""Fit each ablation independently using the same validated cache and seed."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import random
import sys
import torch
from acoustic import fingerprint, read
from proposed_modules.word_completeness_probe import WordCompletenessProbe
from stage01.causal_probe_revision import cut_weights

SEED = 20261214
CONFIG = dict(encoder_dim=1280, hidden_dim=256, kernel_size=3)

def load_cache(run, small=False):
    root = run/'cache_r1/npu_run'
    expected = {(r['id'],c['cut']): c['category'] for r in read(run/'input/train.jsonl') for c in r['cuts']}
    data = []
    for path in sorted(root.glob('features_*.pt')):
        for x,y,m in torch.load(path,map_location='cpu',weights_only=True):
            category = expected.pop((m['id'],m['cut_sample']))
            assert category == m['reference_category'] and bool(y[1,-1]) == (category=='word')
            assert x.shape == (m['frames'],1280) and y.shape == (3,len(x))
            assert m['frames']==48+m['received_old_frames'] and 0<=m['received_old_frames']<=35
            assert fingerprint(x)==m['feature_sha'] and fingerprint(y)==m['label_sha']
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            data.append((x,y,m))
        if small and len(data)>=1200:
            break
    if not small:
        assert not expected and len(data)==19079
    return data

def train(run,out,arm,device,small=False):
    data=load_cache(run,small)
    counts=Counter(m['reference_category'] for _,_,m in data)
    weights=cut_weights(counts)
    torch.manual_seed(SEED)
    probe=WordCompletenessProbe(**CONFIG)
    init=sha256(''.join(fingerprint(p.detach()) for p in probe.parameters()).encode()).hexdigest()
    print('FIT',arm,init,len(data),counts,weights,flush=True)
    probe.to(device)
    optimizer=torch.optim.AdamW(probe.parameters(),lr=1e-3,weight_decay=1e-2)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=8)
    # A fixed padding extent stabilizes accelerator shapes. No padding enters convolution.
    with (out/f'{arm}.jsonl').open('x',buffering=1) as log:
        for epoch in range(1,2 if small else 9):
            order=list(range(len(data)))
            random.Random(SEED+epoch).shuffle(order)
            order_sha=sha256(json.dumps(order).encode()).hexdigest()
            torch.manual_seed(SEED+epoch)
            for start in range(0,48 if small else len(order),24):
                batch=[data[i] for i in order[start:start+24]]
                x=torch.zeros(len(batch),83,1280)
                y=torch.zeros(len(batch),3,83)
                mask=torch.zeros(len(batch),83)
                w=torch.ones(len(batch))
                for j,(feat,tgt,meta) in enumerate(batch):
                    n=len(feat)
                    x[j,:n]=feat
                    y[j,:,:n]=tgt
                    mask[j,:n]=1
                    if arm=='C':
                        w[j]=weights[meta['reference_category']]
                optimizer.zero_grad(set_to_none=True)
                loss=probe.compute_loss(x.to(device),*y.to(device).unbind(1),valid_mask=mask.to(device),
                                        cut_weights=None if arm=='A' else w.to(device))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.,error_if_nonfinite=True)
                optimizer.step()
                print(json.dumps(dict(epoch=epoch,step=start//24+1,loss=loss.item(),norm=norm.item(),
                    lr=optimizer.param_groups[0]['lr'],order_sha=order_sha,init_sha=init),allow_nan=False),file=log)
            scheduler.step()
            state={k:v.detach().cpu() for k,v in probe.state_dict().items()}
            assert all(torch.isfinite(x).all() for x in state.values())
            with (out/f'{arm}{epoch}.pt').open('xb') as f:
                torch.save(dict(config=CONFIG,state_dict=state,arm=arm,epoch=epoch,seed=SEED,order_sha=order_sha,
                                init_sha=init,weights=weights,counts=dict(counts)),f)
            with (out/f'{arm}{epoch}.optimizer.pt').open('xb') as f:
                torch.save(dict(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()),f)
            print('EPOCH',arm,epoch,flush=True)

if __name__=='__main__':
    run,out,rank,world=sys.argv[1:]
    if world=='smoke':
        train(Path(run),Path(out),rank,'cpu',True)
    else:
        from proposed_modules.device_compat import set_local_device
        assert int(world)==3
        train(Path(run),Path(out),'ABC'[int(rank)],set_local_device(int(rank)))

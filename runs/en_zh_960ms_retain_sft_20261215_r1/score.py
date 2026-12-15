"""Summarize matched free decodes with latency on the same nonempty utterances."""
import sys, json, hashlib
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
dev=root.parent/'en_zh_960ms_c2_translation_20261215_r1'
sys.path.insert(0,str(dev))
from metrics import read, summarize, latency

refs={r['id']:r for r in read(dev/'locked/manifest.jsonl')}
final=len(sys.argv)>1
models={'old':read(root/'original_r1_verified.jsonl')}
if final:
    models['new']=read(root/'adapted_r1_verified.jsonl')
    directory=root/sys.argv[1]/'npu_run'
    assert 'COMPLETE quality' in (directory/'run.log').read_text()
    info=json.loads((directory/'summary.json').read_text())
    assert info['input_sha256']==hashlib.sha256((root/'xl_input.jsonl').read_bytes()).hexdigest()
    xl=json.loads((directory/'scores.json').read_text())
    assert set(xl)=={r['id'] for r in read(root/'xl_input.jsonl')}
results={}
for group in ['natural','hard']:
    empty={r['id'] for rows in models.values() for r in rows if r['group']==group and not r['instance']['prediction'].strip()}
    for model,rows in models.items():
        scores={k.split(':',1)[1]:v for k,v in xl.items() if k.startswith(model+':')} if final else None
        for arm in sorted({r['arm'] for r in rows if r['group']==group}):
            batch=[r for r in rows if r['group']==group and r['arm']==arm]
            assert len(batch)==30
            values=summarize(batch,refs,scores)
            lag=[latency(r,refs[r['id']]['target_text']) for r in batch if r['id'] not in empty]
            values['shared']=dict(n=len(lag),**{k:mean(x[k] for x in lag) for k in ['cu_laal','ca_laal']})
            results[f'{group}_{model}_{arm}']=values
            print(group,model,arm,values['total'],round(values['bleu'],2),round(values['chrf'],2),
                  values['empty'],len(lag),round(values['shared']['ca_laal']),round(values['rtf'],2))
with (root/('matrix_summary.json' if final else 'original_summary.json')).open('x') as f:
    json.dump(results,f,indent=2,allow_nan=False)

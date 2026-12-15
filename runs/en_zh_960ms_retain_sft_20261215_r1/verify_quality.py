"""Recalculate the sentence-level tables and leave-one-utterance sensitivity."""
import statistics
import sys

from paired_matrix import audit, load, root, prior

sys.path.insert(0, str(prior))
from metrics import summarize, latency

refs, table, summary = audit()
ratings = load(root/'paired_matrix.json')
xl = load(root/'quality_r1/npu_run/scores.json')
for group in ('natural', 'hard'):
    ids = [uid for uid, ref in refs.items() if ref['group'] == group]
    empty = {uid for (uid, base, arm), r in table.items() if uid in ids and not r['instance']['prediction'].strip()}
    for key in ratings[group]['stats']:
        base, arm = key.split('_', 1)
        batch = [table[uid,base,arm] for uid in ids]
        per_model = {k.split(':', 1)[1]: v for k, v in xl.items() if k.startswith(base+':')}
        actual = summarize(batch, refs, per_model)
        comparable = [latency(r, refs[r['id']]['target_text']) for r in batch if r['id'] not in empty]
        actual['shared'] = dict(n=len(comparable), **{k: statistics.mean(v[k] for v in comparable)
                                                    for k in ('cu_laal','ca_laal')})
        import json
        assert json.loads(json.dumps(actual, allow_nan=False)) == summary[group+'_'+key]
        if arm == 'c2':
            for omit in ([36,60] if group == 'natural' else [20,24]):
                keep = [r for r in batch if r['reference'] != omit]
                assert len(keep) == 29
                s = summarize(keep, refs, per_model)
                print(group,base,omit,round(s['bleu'],3),round(s['xl'],5))
print('QUALITY_VERIFIED',len(summary),len(xl))

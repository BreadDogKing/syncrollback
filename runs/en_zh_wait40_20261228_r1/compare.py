"""Paired corpus and macro statistics for one segment per talk.

Use the same integer draws across arms. Every reference and hypothesis stays
paired during resampling. Scores are recomputed from sufficient statistics.
"""
import numpy as np
from sacrebleu.metrics import BLEU, CHRF
from omnisteval.data import Instance
from omnisteval.scoring import LAALScorer


def measure(rows):
    """Each row is one talk-policy result, ordered identically across policies."""
    cu, ca = LAALScorer(), LAALScorer(computation_aware=True)
    for r in rows:
        event = Instance(prediction=r['mt'], reference=''.join(r['ref'].split()),
                         latency_unit='char', source_length=r['duration_ms'],
                         emission_cu=r['delays'], emission_ca=r['elapsed'])
        r['CU_LAAL'] = cu.compute(event)
        r['CA_LAAL'] = ca.compute(event)
        r['RTF'] = r['compute_ms'] / r['duration_ms']


def corpus(metric, hyps, refs, draws):
    counts = np.array(metric._extract_corpus_statistics(hyps, [refs]), dtype=np.int64)
    score = metric.corpus_score(hyps, [refs]).score
    assert abs(metric._compute_score_from_stats(counts.sum(0).tolist()).score - score) < 1e-8
    sims = np.array([metric._compute_score_from_stats(c.tolist()).score
                     for c in counts[draws].sum(1)])
    for i in (0, len(draws)-1):
        h, r = ([lst[j] for j in draws[i]] for lst in (hyps, refs))
        assert abs(metric.corpus_score(h, [r]).score - sims[i]) < 1e-8
    return score, sims


def compare(by_arm, pairs, seed=20261216, repeats=2000):
    ref_arm = next(iter(by_arm.values()))
    ids = [r['id'] for r in ref_arm]
    assert len(set(ids)) == len(ids)
    draws = np.random.default_rng(seed).integers(len(ids), size=(repeats, len(ids)))
    res = dict(n=len(ids), seed=seed, repeats=repeats, arms={}, paired={})
    sims = {}
    refs = [r['ref'] for r in ref_arm]
    for arm, rows in by_arm.items():
        assert [r['id'] for r in rows] == ids and [r['ref'] for r in rows] == refs
        vals, samples = {}, {}
        hyps = [r['mt'] for r in rows]
        for k, metric in [('BLEU', BLEU(tokenize='zh', effective_order=True)), ('chrF', CHRF())]:
            vals[k], samples[k] = corpus(metric, hyps, refs, draws)
        for k in ('XL','CU_LAAL','CA_LAAL','RTF','first_ms','first_ca_ms','old_frames','empty_turns'):
            if k not in rows[0]:
                continue
            x = np.array([r[k] for r in rows], dtype=float)
            assert np.isfinite(x).all(), (arm, k)
            vals[k], samples[k] = float(x.mean()), x[draws].mean(1)
        vals['empty_hypotheses'] = sum(not h.strip() for h in hyps)
        vals['nonfinal_turns'] = sum(r['cuts'] for r in rows)
        for k in ('old_frames','ordinary','deferred','empty_turns','truncations','non_eos','full_rejections'):
            vals['sum_'+k] = sum(r[k] for r in rows)
        vals['per_cut'] = vals['sum_old_frames'] / vals['nonfinal_turns']
        vals['max_carry'] = max(r['max_carry'] for r in rows)
        res['arms'][arm] = vals
        sims[arm] = samples
    for a, b in pairs:
        same = np.array([r['mt']==q['mt'] for r, q in zip(by_arm[a], by_arm[b], strict=True)])
        z = {'identical': int(same.sum())}
        for k in sims[a]:
            if k not in sims[b]:
                continue
            delta = res['arms'][a][k] - res['arms'][b][k]
            interval = np.quantile(sims[a][k]-sims[b][k], [.025,.975]).tolist()
            z[k] = {'delta':delta,'ci95':interval}
        if 'XL' in z:
            dx = np.array([r['XL'] - q['XL'] for r,q in zip(by_arm[a], by_arm[b], strict=True)])
            z['same_max_abs_XL'] = float(np.max(np.abs(dx[same]),initial=0))
            dx[same] = 0
            z['XL_tied'] = dict(delta=float(dx.mean()), ci95=np.quantile(
                dx[draws].mean(1), [.025,.975]).tolist(), wins=int((dx>0).sum()),
                losses=int((dx<0).sum()), ties=int((dx==0).sum()))
        res['paired'][a+' - '+b] = z
    return res

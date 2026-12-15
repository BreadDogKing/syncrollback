"""Audit paired raw scores and submitted word timings on a common source clock."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import json
import math
import statistics

import numpy as np

from stage01.c2_semantics import outcome_counts
from blind_rate import parse
from blind_delta import prior, root, read
from stage01.c2_translation import audit_repeated_pair, audit_translation, fixed_schedule, source_targets


def load(path):
    return json.loads(path.read_text())


def sample_stats(rows):
    # Each row is one paired word (or one sentence for XCOMET).
    totals = defaultdict(lambda: [0, 0.0])
    for talk, diff in rows:
        totals[talk][0] += 1
        totals[talk][1] += diff
    mat = np.array(list(totals.values()))
    count, net = mat.sum(axis=0)
    choices = np.random.default_rng(20261215).integers(len(mat), size=(10000, len(mat)))
    den, num = mat[choices].sum(axis=1).T
    per_talk = [int(np.sign(b)) for a, b in totals.values()]
    return dict(n=int(count), net=net, delta=net/count,
                ci=np.quantile(num/den, [.025, .975]).tolist(),
                talks=[per_talk.count(z) for z in (1, 0, -1)])


def audit():
    references = read(prior/'locked/manifest.jsonl')
    refs = {r['id']: r for r in references}
    assert len(refs) == len(references) == 60
    summary = load(root/'matrix_summary.json')
    scores = load(root/'quality_r1/npu_run/scores.json')
    info = load(root/'quality_r1/npu_run/summary.json')
    source = root/'xl_input.jsonl'
    assert info['input_sha256'] == sha256(source.read_bytes()).hexdigest()
    inputs = {r['id']: r for r in read(source)}
    assert set(scores) == set(inputs) == set(info['ids']) and len(scores) == len(info['ids']) == 900
    assert info['device'] == 'npu' and info['empty_hypotheses'] == 12
    table = {}
    for tag, base in [('original_r1', 'old'), ('adapted_r1', 'new')]:
        plans = load(root/tag/'npu_run/schedule.json')
        if base == 'old':
            for g, schedules in load(prior/'translate_r2/npu_run/schedule.json').items():
                plans[g].update(schedules)
        batch = read(root/(tag+'_verified.jsonl'))
        assert len(batch) == 450
        for r in batch:
            uid, arm, group = r['id'], r['arm'], r['group']
            ref = refs[uid]
            assert ref['group'] == group and source_targets(ref) == ref['targets']
            quota = plans[group].get(arm, {}).get(uid)
            ledger = audit_translation(ref, r['turns'], arm, quota)
            assert ledger == r['ledger']
            code = ':'.join([base, arm, uid])
            assert inputs[code] == dict(id=code, src=ref['source_text'], ref=ref['target_text'],
                                        mt=''.join(t['accepted_text'] for t in r['turns']).strip())
            assert math.isfinite(scores[code]['score'])
            assert (uid, base, arm) not in table
            table[uid, base, arm] = dict(r, xl=scores[code]['score'])
        for group in ('natural', 'hard'):
            records = [r for r in references if r['group'] == group]
            assert len(records) == 30 and len({r['talk'] for r in records}) == 20
            for fixed, arm in [('fixed', 'c2'), ('fixed_tight', 'tight'), ('fixed_mfa', 'mfa')]:
                if fixed == 'fixed_mfa' and group == 'natural':
                    continue
                totals = {r['id']: table[r['id'], base, arm]['ledger']['total'] for r in records}
                assert plans[group][fixed] == fixed_schedule(records, totals)
                assert sum(totals.values()) == sum(table[r['id'], base, fixed]['ledger']['total'] for r in records)
            for r in records:
                uid = r['id']
                audit_repeated_pair(r, table[uid, base, 'c2']['turns'], table[uid, base, 'repeat']['turns'])
    for (uid, base, arm), r in table.items():
        old = table[uid, 'old', arm]
        assert old['ledger'] == r['ledger']
        for a,b in zip(r['turns'], old['turns'], strict=True):
            assert all(a[k] == b[k] for k in ('planned_retain_frames','raw_slice_start_sample',
                       'encoder_start_sample', 'raw_end_frame', 'end_sample', 'committed_audio_frames'))
    ratings = load(root/'rated_matrix.json')
    assert parse() == ratings
    blind = {f['code']: f for f in read(root/'matrix_blind.jsonl')}
    assigned = set()
    for rec in read(root/'matrix_key.jsonl'):
        uid, code = rec['id'], rec['code']
        f = blind.pop(code)
        assert f['src'] == refs[uid]['source_text'] and f['ref'] == refs[uid]['target_text']
        assert [(t['word'], t['observe']+1) for t in refs[uid]['targets']] == [
            (w['index'], w['observe']) for w in f['words']]
        for base, arm in rec['arms']:
            assert (uid, base, arm) not in assigned
            assigned.add((uid, base, arm))
            r = table[uid, base, arm]
            assert [t['accepted_text'] for t in r['turns']] == f['commits']
            r['judgments'] = {w['index']: j for w,j in zip(f['words'], ratings[code]['judgments'], strict=True)}
            r['reference'] = int(ratings[code]['base'][:-1])
    assert not blind and assigned == set(table)
    for w in read(prior/'word_panel.jsonl'):
        for arm, j in w['judgments'].items():
            assert table[w['id'], 'old', arm]['judgments'][w['word']] == j
    return refs, table, summary


def analysis():
    refs, table, summary = audit()
    out = {}
    for group in ['natural', 'hard']:
        uids = [u for u, ref in refs.items() if ref['group'] == group]
        arms = ['zero','fixed','c2','repeat','mfa','tight','fixed_tight']
        if group == 'hard':
            arms.append('fixed_mfa')
        def num(uid):
            return table[uid,'old','c2']['reference']
        anomaly, = [u for u in uids if num(u) == (36 if group == 'natural' else 20)]
        keys = [(b, a) for b in ['old','new'] for a in arms]
        empty = {u for u in uids if any(not table[(u,)+k]['instance']['prediction'].strip() for k in keys)}
        assert empty == ({anomaly} if group == 'hard' else set())
        strict = [(u,t['word']) for u in uids for t in refs[u]['targets'] if t['edge']=='strict']
        known = [(u,w) for u,w in strict if all(table[(u,)+k]['judgments'][w]['known'] for k in keys)]
        assert len(known) == (128 if group == 'natural' else 155)
        assert all(all(table[(u,)+k]['judgments'][w]['known'] == ((u,w) in known) for k in keys) for u,w in strict)
        def val(u, w, k, metric):
            r = table[(u,)+k]
            return r['xl'] if metric == 'xl' else int(r['judgments'][w][metric])
        def pair(metric, coeffs, omit=False):
            targets = [(u,None) for u in uids] if metric == 'xl' else known
            terms = [(refs[u]['talk'], sum(coef*val(u,w,k,metric) for k,coef in coeffs))
                     for u,w in targets if not (omit and u == anomaly)]
            s = sample_stats(terms)
            if metric != 'xl' and len(coeffs) == 2:
                s['wins'] = sum(d>0 for _,d in terms)
                s['losses'] = sum(d<0 for _,d in terms)
            return s
        stats = {}
        for k in keys:
            label = '_'.join(k)
            rows = [table[(u,)+k] for u in uids]
            words = [table[(u,)+k]['judgments'][w] for u,w in known]
            auto = summary[group+'_'+label]
            assert abs(auto['xl'] - statistics.mean(r['xl'] for r in rows)) < 1e-10
            assert auto['shared']['n'] == 30 - len(empty)
            waits = [[t['immediate_eos_wait'] for t in r['turns']] for r in rows]
            streaks = [max((len(list(items)) for flag,items in groupby(x) if flag),default=0) for x in waits]
            special = table[(anomaly,)+k]
            abnormal = [special['judgments'][w] for u,w in known if u==anomaly]
            outcomes = outcome_counts(words)
            stats[label] = dict(
                **outcomes,
                timely=sum(j['timely'] for j in words), final=sum(j['final'] for j in words),
                rescued=sum(j['late'] and j['final'] for j in words),
                miss=outcomes['final_missed'],
                wrong=outcomes['first_wrong'],
                conflict=sum(j['conflict'] for j in words),
                lost=sum(j['timely'] and j['lost'] for j in words), waits=sum(map(sum,waits)),
                streak=max(streaks), long_wait=sum(z>=5 for z in streaks),
                special=[sum(j[m] for j in abnormal) for m in ('timely','final')],
                special_xl=special['xl'], special_wait=sum(t['immediate_eos_wait'] for t in special['turns']),
                special_n=len(abnormal), special_turns=len(special['turns']))
            print(group, label, *stats[label].values())
        contrasts = {}
        for a,b in [('c2','zero'),('c2','fixed'),('c2','repeat'),('tight','fixed_tight'),
                    ('mfa','fixed_mfa' if group=='hard' else 'fixed')]:
            new = [(('new', a), 1), (('new', b), -1)]
            old = [(('old', a), 1), (('old', b), -1)]
            terms = {'old':old, 'new':new, 'interaction':new+[(k,-v) for k,v in old]}
            contrasts[a+'-'+b] = terms
        for arm in arms:
            contrasts[arm] = {'change':[(('new',arm),1),(('old',arm),-1)]}
        comparisons = {}
        for label,variants in contrasts.items():
            comparisons[label] = {mode:{m:dict(full=pair(m,v), omit=pair(m,v,True))
                                  for m in ['timely','final','xl']} for mode,v in variants.items()}
        sensitivity = []
        for u in uids:
            a,b = table[u,'new','c2'],table[u,'old','c2']
            words = [w for uid,w in known if uid == u]
            sensitivity.append(dict(id=u,talk=refs[u]['talk'],ordinal=num(u),n=len(words),
                xl=a['xl']-b['xl'], **{m:sum(int(a['judgments'][w][m])-int(b['judgments'][w][m])
                    for w in words) for m in ('timely','final')}))
        out[group] = dict(n=len(known),unknown=len(strict)-len(known), stats=stats,
                          pairs=comparisons, by_sentence=sensitivity)
    return out


if __name__ == '__main__':
    results = analysis()
    with (root/'paired_matrix.json').open('x') as f:
        json.dump(results,f,indent=2,allow_nan=False)

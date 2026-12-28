"""Pair the same source word on its first cut, then compare the observation turn."""
from collections import Counter
from paired_matrix import audit


def summarize_gains():
    refs, table, _ = audit()
    for group in ('natural','hard'):
        for base in ('old','new'):
            for control in ('fixed', 'zero'):
                counts = Counter()
                later = Counter()
                early = Counter()
                for uid,rec in refs.items():
                    if rec['group'] != group:
                        continue
                    a,b = (table[uid,base,k] for k in ('c2',control))
                    for t in rec['targets']:
                        if t['edge'] != 'strict':
                            continue
                        i,w = t['first'],t['word']
                        x,y = (r['judgments'][w] for r in (a,b))
                        if not x['known'] or not y['known']:
                            continue
                        full = [r['ledger']['cuts'][i]['coverage']=='full' for r in (a,b)]
                        if full != [True, False]:
                            continue
                        for key, counter in [('timely',counts),('final',later)]:
                            kind = 'both' if x[key] and y[key] else 'win' if x[key] else 'loss' if y[key] else 'neither'
                            counter[kind] += 1
                            if key == 'timely' and kind in ('win', 'loss'):
                                correct = x['correct'] if kind == 'win' else y['correct']
                                if correct <= i:
                                    early[kind] += 1
                print(group, base, control, sum(counts.values()), dict(counts), dict(later), dict(early))


if __name__ == '__main__':
    summarize_gains()

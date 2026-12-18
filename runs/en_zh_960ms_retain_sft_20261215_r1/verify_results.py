"""Cross-check all contrasts, word counts, and current scores against raw receipts."""
from paired_matrix import audit, root, load, analysis


def test_contrasts():
    frozen = load(root/'paired_matrix.json')
    stats = analysis()
    # The original matrix stores wrong as an event, not a sentence-final outcome.
    from copy import deepcopy
    comparable = deepcopy(stats)
    for group in comparable.values():
        for item in group['stats'].values():
            for key in ('final_correct', 'final_wrong', 'final_missed', 'first_wrong', 'n_scorable', 'unknown'):
                del item[key]
    assert comparable == frozen
    refs,table,summary = audit()
    for group in stats:
        g = stats[group]
        for arm, item in g['stats'].items():
            assert item['final_correct'] + item['final_wrong'] + item['final_missed'] == item['n_scorable'] == g['n']
            assert item['first_wrong'] == item['wrong'] and item['final_correct'] == item['final']
        arms = [('c2','zero'), ('c2','fixed'), ('c2','repeat'), ('tight','fixed_tight')]
        for a,b in arms:
            for metric in ('timely','final','xl'):
                s = g['pairs'][a+'-'+b]
                for pop in ['full','omit']:
                    actual = s['interaction'][metric][pop]
                    assert abs(actual['delta'] - (s['new'][metric][pop]['delta']-s['old'][metric][pop]['delta'])) < 1e-10
                if metric == 'xl':
                    continue
                for base in ('old','new'):
                    lhs,rhs = (g['stats'][base+'_'+x][metric] for x in (a,b))
                    pair = s[base][metric]['full']
                    assert pair['wins']-pair['losses'] == lhs-rhs == pair['net']
        for a, ref in refs.items():
            if ref['group'] != group:
                continue
            for b in ('old','new'):
                for arm in ('c2','repeat','zero','fixed','mfa','tight','fixed_tight'):
                    row = table[a,b,arm]
                    assert all(len(t['accepted_ids'])<=48 and not t['external_rule_truncated'] for t in row['turns'])
        print(group, 'verified', g['n'], g['unknown'], len(g['stats']))
    print('VERIFIED_ALL', len(table))


if __name__ == '__main__':
    test_contrasts()

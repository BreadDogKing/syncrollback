"""Expand a strategy-hidden AI delta reading against fixed historical text and times."""
from blind_delta import read, groups, prior, root, key
from stage01.c2_semantics import parse_judgment
import json


def parse():
    rows, old = groups()
    references = {code: (k, marks) for k, (code, marks) in old.items()}
    extras = {}
    for line in (root/'rater_delta.txt').read_text().splitlines():
        ids, base, *labels = line.split()
        for index in ids.split(','):
            code = f'R{int(index):04}'
            assert code not in extras
            extras[code] = (base, ' '.join(labels) if labels else references[base][1])
    forms = {}
    for idx, batch in rows.items():
        for form in batch:
            k = key(form)
            code = form['code']
            base, marks = old[k] if k in old else extras.pop(code)
            orig = references[base][0]
            assert orig[:2] == k[:2] and orig[-1] == k[-1] and int(base[:-1]) == idx
            assert len(marks.split()) == len(form['words']), (code, marks)
            parsed = [parse_judgment(mark, form['commits'], w['observe']-1)
                      for w, mark in zip(form['words'], marks.split(), strict=True)]
            assert code not in forms
            forms[code] = dict(base=base, reused=k in old, marks=marks, judgments=parsed)
    assert not extras and len(forms)==402
    return forms


if __name__ == '__main__':
    forms = parse()
    print(len(forms), sum(r['reused'] for r in forms.values()), sum(len(r['judgments']) for r in forms.values()))
    with (root/'rated_matrix.json').open('x') as f:
        json.dump(forms, f, allow_nan=False)

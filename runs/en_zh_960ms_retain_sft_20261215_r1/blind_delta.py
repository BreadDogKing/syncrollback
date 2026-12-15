"""Compare strategy-hidden turn histories to previously rated exact histories."""
import json
from pathlib import Path
import sys
from collections import defaultdict

root = Path(__file__).resolve().parent
prior = root.parent / 'en_zh_960ms_c2_translation_20261215_r1'


def read(path):
    return list(map(json.loads, path.open()))


def key(form):
    return (form['src'], form['ref'], tuple(form['commits']),
            tuple((w['index'], w['label'], w['observe']) for w in form['words']))


def groups():
    codes = {}
    for line in (prior / 'ratings.txt').read_text().splitlines():
        if line.strip():
            names, marks = line.split(' ', 1)
            for code in names.split(','):
                codes[code] = marks
    old = read(prior / 'blind_forms.jsonl')
    prior_codes = {key(f): (f['code'], codes[f['code']]) for f in old}
    assert len(prior_codes) == 176
    by_src = {f['src']: int(f['code'][:-1]) for f in old}
    assert len(by_src) == 60
    data = defaultdict(list)
    for form in read(root / 'matrix_blind.jsonl'):
        data[by_src[form['src']]].append(form)
    return data, prior_codes


def compact(turns):
    return '|'.join(t or '-' for t in turns)


if __name__ == '__main__':
    import difflib
    data, prior_codes = groups()
    for idx in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
        forms = data[idx]
        old = [f for f in forms if key(f) in prior_codes]
        new = [f for f in forms if key(f) not in prior_codes]
        if not new:
            continue
        print(idx, forms[0]['src'])
        print(' '.join(w['label'] + str(w['observe']) for w in forms[0]['words']))
        seen = set()
        for f in new:
            ref = max(old, key=lambda g: difflib.SequenceMatcher(None, f['commits'], g['commits']).ratio())
            code, marks = prior_codes[key(ref)]
            if code not in seen:
                print(code,marks,compact(ref['commits']))
                seen.add(code)
            print(int(f['code'][1:]),code,' '.join(f'{i}:{t or "-"}' for i,(s,t) in enumerate(
                zip(ref['commits'],f['commits'],strict=True),1) if s!=t))

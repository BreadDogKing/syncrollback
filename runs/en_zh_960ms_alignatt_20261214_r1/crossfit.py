"""Post-hoc sensitivity. Each outer test talk excluded from both natural and move training."""

from score import data, H, talks, unique, folds, read_a, stats, combine, movement, average, stim, base, boot
import numpy as np
from export_metrics import save


def crossfit(offset=1):
    hits = np.zeros(len(data))
    estimates = []
    natural = []
    movement_hits = []
    audio = []
    for i, r in enumerate(data):
        a = read_a(r, offset)
        natural.append(stats(a, i)["hit40"])
        audio.append(a)
    natural = np.array(natural)
    mov, mae, g, p = movement(offset)
    unique_move = sorted(set(g))
    outer = {t: i % 5 for i, t in enumerate(unique)}
    for k, t in enumerate(sorted(set(g) - set(talks))):
        outer[t] = k % 5
    for f in range(5):
        train = folds != f
        move_train = np.array([outer[t] != f for t in g])
        assert not set(g[move_train]) & set(talks[~train])
        score = average(natural[train], talks[train])
        error = average(mae[move_train], g[move_train])
        # Independent simplified screen. No threshold, controls or donor selection from the test fold.
        sel = [h for h in sorted(range(H), key=lambda h: (-score[h], error[h], h)) if error[h] < 150][:8]
        estimates.append(dict(fold=f, heads=sel, held_talks=sorted(set(talks[~train]))))
        for i in np.flatnonzero(~train):
            hits[i] = stats(combine(audio[i], [sel]), i)["hit40"][0]
        _, m, _, _ = movement(offset, [sel])
        movement_hits.extend((g[i], float(m[i, 0])) for i in np.flatnonzero(~move_train))
    move_group = np.array([k for k, _ in movement_hits])
    move_errors = np.array([x for _, x in movement_hits])
    assert len(move_group) == len(stim)
    return dict(
        folds=estimates,
        natural=boot(hits, talks),
        gain=boot(hits - base, talks),
        micro=int(hits.sum()),
        move=boot(move_errors, move_group),
        move_gain=boot(150 - move_errors, move_group),
        paired={
            t: [int((talks == t).sum()), int(hits[talks == t].sum()), int(base[talks == t].sum())]
            for t in unique
        },
    )


result = {name: crossfit(j) for j, name in enumerate(["predict", "readback"])}
for k, r in result.items():
    print(k, {a: b for a, b in r.items() if a not in ["paired", "folds"]})
save("crossfit.json", result)

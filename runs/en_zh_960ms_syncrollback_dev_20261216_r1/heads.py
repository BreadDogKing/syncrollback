"""Cross-fitted readback diagnostics. Run with access to the private arrays."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import unicodedata

import numpy as np

from archive import MOVE, OLD, dump, load_archive, rows

LEGACY = [(5,4), (15,11), (12,24), (11,10), (12,25), (19,27), (13,10), (5,13)]
MIXED = [(15,9), (15,11), (15,8), (18,15), (12,24), (19,27), (13,14)]
GROUPS = {"K1": MIXED[:1], "K3": MIXED[:3], "Mixed-K7": MIXED, "Legacy-K8": LEGACY}
CLOSED = set("的了是就在也都和与或而把被于还很又吗呢吧啊着过地得及并但从为以对而且因为所以如果但是或者".split())
CLOSED.update("的了是就在也都和与或而把被于还很又吗呢吧啊着过地得及并但从为以对")
CLOSED.update(["而且", "因为", "所以", "如果", "但是", "或者"])


def signed_error(peak, intervals):
    p = np.asarray(peak) * 320
    errors = np.stack([np.minimum(p-a, 0) + np.maximum(p-b, 0) for a, b in intervals])
    return np.take_along_axis(errors, np.abs(errors).argmin(axis=0, keepdims=True), axis=0)[0] / 16


def score(mat, key):
    p = mat.mean(0, dtype=np.float64)
    mass = p.sum()
    if mass <= 1e-8:
        return (-1., ""), 0
    if len(mat) == 1:
        norm = p[p > 0]/mass
        quality = 1 + (norm*np.log(norm)).sum()/np.log(max(len(p), 2))
    else:
        peaks = mat.argmax(1)
        quality = 1/(1+np.median(np.abs(peaks-np.median(peaks)))/2)
    return (float(mass*quality), sha256(str(key).encode()).hexdigest()), int(p.argmax())


def movement(arrays, indices=None):
    peaks = []
    for a in arrays:
        x = a if indices is None else a[indices].mean(0, keepdims=True)
        peaks.append(x.argmax(1))
    return (np.stack(peaks[1:])-peaks[0])*20


def select(errors, hit, deltas, targets):
    mae = np.abs(deltas[:, :2]-targets).mean((0,1))
    ranking = hit.mean(0) - (mae + np.abs(deltas[:, 2]).mean(0))/1000
    chosen = []
    for h in np.argsort(-ranking, kind="stable").tolist():
        for k in chosen:
            x, y = errors[:, h], errors[:, k]
            rho = np.corrcoef(x, y)[0, 1] if x.std() and y.std() else 1
            union = (hit[:, h] | hit[:, k]).sum()
            jaccard = (hit[:, h] & hit[:, k]).sum()/union if union else 1
            if rho > .9 and jaccard > .9:
                break
        else:
            chosen.append(h)
            if len(chosen) == 8:
                return chosen
    raise ValueError("Insufficient complementary heads")


def interval(talks, y):
    unique = sorted(set(talks))
    sums = np.asarray([[y[talks == t].sum(), (talks == t).sum()] for t in unique])
    draw = np.random.default_rng(20261216).integers(len(sums), size=(2000, len(sums)))
    hits, counts = sums[draw].sum(1).T
    return [float(y.mean()), *np.quantile(hits/counts, [.025, .975]).tolist()]


def tokenize(turns, anchors):
    tokens, positive = {}, {}
    for r in anchors:
        for k in range(*r["token"]):
            positive.setdefault((r["idx"], r["turn"], k), []).extend(r["intervals"])
    for (i, j), t in turns.items():
        for k, (left, right) in enumerate(zip(t["parts"], t["parts"][1:])):
            x = right[len(left):].strip()
            if (i, j, k) in positive:
                tokens[i, j, k] = "anchor"
            elif x in CLOSED:
                tokens[i, j, k] = "function"
            elif x and all(unicodedata.category(c).startswith("P") for c in x):
                tokens[i, j, k] = "punct"
    return tokens, positive


def evaluate():
    panel, turns, audio = load_archive()
    anchors = [r for r in rows(OLD/"anchors.jsonl") if r["status"] != "partial"]
    assert Counter(r["status"] for r in anchors) == dict(current=139, history=40)
    stim = rows(OLD/"stimuli.jsonl")
    assert len(stim) == 32
    moves = [[np.load(MOVE/f"move{i}_{j}.npy")[1] for j in range(4)] for i in range(32)]
    delta = np.stack([movement(m) for m in moves])
    targets = np.array([r["sign"] for r in stim])[:, None, None]*np.array([100, 200])[None, :, None]
    talks = np.array([r["talk"] for r in anchors])
    mt = [Path(r["wav_path"]).stem for r in stim]
    nt = [Path(r["wav_path"]).stem for r in panel]
    def fold_map(names):
        order = sorted(names, key=lambda t: sha256(f"20261214:{t}".encode()).digest())
        return {t: i%5 for i, t in enumerate(order)}
    fold = fold_map(set(talks))
    fold.update(fold_map((set(mt) | set(nt)) - set(talks)))
    af = np.array([fold[t] for t in talks])
    mf = np.array([fold[t] for t in mt])
    matrices = []
    for r in anchors:
        i, j = r["idx"], r["turn"]
        assert nt[i] == r["talk"] and r["intervals"][-1][1] <= turns[i, j]["sl"]["cut"]
        assert (r["status"] == "history") == (r["intervals"][-1][1] <= turns[i, j]["sl"]["start"])
        start, stop = r["token"]
        assert turns[i, j]["ids"][start:stop] == r["token_ids"]
        matrices.append(audio[i, j][:, start:stop].mean(1))
    errors = np.stack([signed_error(m.argmax(1), r["intervals"]) for m, r in zip(matrices, anchors)])
    hits = (np.abs(errors) <= 40) & np.stack([m.sum(1)>1e-8 for m in matrices])
    choices = [select(errors[af != f], hits[af != f], delta[mf != f], targets[mf != f]) for f in range(5)]
    dump("dedup.json", dict(by_fold=choices, descriptive=select(errors, hits, delta, targets)))
    tokens, positive = tokenize(turns, anchors)
    pred, report = {}, {}
    for name in [*GROUPS, "Dedup-K8"]:
        gates, obs, md = [], [], []
        counts = np.zeros((len(anchors), 3), dtype=int)
        for f in range(5):
            idx = choices[f] if name == "Dedup-K8" else [l*32+h for l, h in GROUPS[name]]
            training, test = [], []
            for key, kind in tokens.items():
                i, j, k = key
                quality, peak = score(audio[i, j][idx, k], key)
                if fold[nt[i]] == f:
                    test.append((kind, quality))
                elif kind == "anchor" and quality[0] >= 0 and abs(signed_error(peak, positive[key])) <= 40:
                    training.append(quality)
            keep = round(.90 * len(training))
            threshold = sorted(training, reverse=True)[keep-1]
            assert sum(q >= threshold for q in training) == keep
            gates.append(dict(n=len(training), kept=keep, threshold=threshold))
            obs.extend((k, q[0], q >= threshold) for k, q in test)
            for a in np.flatnonzero(af == f):
                r = anchors[a]
                q, peak = score(matrices[a][idx], (r["idx"], r["turn"], r["token"][0]))
                hit = int(q[0] >= 0 and abs(signed_error(peak, r["intervals"])) <= 40)
                counts[a] = [hit and q >= threshold, q >= threshold, hit]
            for a in np.flatnonzero(mf == f):
                md.append((movement(moves[a], idx)[:, 0], targets[a, :, 0]))
        assert len(obs) == len(tokens) and len(md) == 32
        pred[name] = counts
        shifts, gold = map(np.array, zip(*md))
        directions = shifts[:, :2]*gold > 0
        split = {}
        pos = np.asarray([q for k, q, valid in obs if k == "anchor"])
        for kind in ["anchor", "function", "punct", "negative"]:
            subset = [(q, v) for k, q, v in obs if (k != "anchor" if kind == "negative" else k == kind)]
            neg = np.array([q for q, v in subset])
            diffs = pos[:, None]-neg
            split[kind] = dict(n=len(subset), abstain=sum(not v for q, v in subset),
                               auc=float(((diffs>0)+.5*(diffs==0)).mean()) if kind != "anchor" and len(neg) else None)
        report[name] = dict(gates=gates, rows=split, direction=int(directions.sum()),
                            both=int(directions.all(1).sum()), mae=float(abs(shifts[:, :2]-gold).mean()),
                            silence=float(abs(shifts[:, 2]).mean()), stationary=None)
    for name, y in pred.items():
        for status in ("current", "history"):
            mask = np.array([r["status"] == status for r in anchors])
            hit, kept, raw = y[mask].sum(0).tolist()
            diff = y[mask, 0]-pred["Legacy-K8"][mask, 0]
            report[name][status] = dict(n=int(mask.sum()), hit=hit, kept=kept, raw=raw,
                talks=len(set(talks[mask])), rate=interval(talks[mask], y[mask, 0]),
                vs_legacy=interval(talks[mask], diff))
    dump("heads.json", report)
    dump("private_anchor_predictions.json", {k:y.tolist() for k, y in pred.items()})
    for k, r in report.items():
        print(k, r["current"]["hit"], r["history"]["hit"], r["direction"], r["mae"], r["silence"])


if __name__ == "__main__":
    evaluate()

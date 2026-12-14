from visible import d, out, read, turns, talk, panel, json
from collections import Counter
import hashlib, csv
import numpy as np

seed = 20261214
H = 1152
move = d / "move_r1/npu_run"
data = [r for r in read("anchors") if r["status"] != "partial"]
stim = read("stimuli")
tr = {i: turns(i) for i in range(40) if i != 9}
talks = np.array([r["talk"] for r in data])
unique = sorted(set(talks), key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).digest())
folds = np.array([unique.index(t) % 5 for t in talks])


def average(x, groups=talks):
    return np.stack([x[groups == t].mean(axis=0) for t in sorted(set(groups))]).mean(axis=0)


def boot(x, groups, macro=True):
    names = sorted(set(groups))
    nums = np.array([np.sum(x[groups == t], axis=0) for t in names])
    den = np.array([(groups == t).sum() for t in names])
    if macro:
        nums = nums / den
        den = np.ones_like(den)
    ids = np.random.default_rng(seed).integers(len(names), size=(2000, len(names)))
    samples = nums[ids].sum(axis=1) / den[ids].sum(axis=1)
    return [float(nums.sum() / den.sum()), *map(float, np.percentile(samples, [2.5, 97.5]))]


def baseline():
    pred = []
    features = []
    target = []
    info = []
    for a in data:
        i, j = a["idx"], a["turn"]
        t = tr[i][j]
        u, v = a["token"]
        y = (u + v) / 2
        rel = y / len(t["ids"])
        n = len(t["samples"])
        cur = t["sl"]["frames"]
        vad = [z for k in tr[i][: j + 1] for z in k["vad"]]
        last = max([l for l, x in enumerate(vad) if x >= 0.5], default=n - 1)
        past = len(t["accepted"]) - len(t["ids"])
        words = panel[i]["word_intervals"]
        size = sum(len(k["samples"][-k["sl"]["frames"] :]) for k in tr[i])
        left = round(words[0][0] / 320)
        right = min(size, round(words[-1][1] / 320))
        nt = len(tr[i][-1]["accepted"])
        pred.append(
            [
                n - 1,
                last,
                n * rel,
                n - cur + cur * rel,
                n * (past + y) / len(t["accepted"]),
                left + (right - left) * (past + y) / nt,
            ]
        )
        features.append([1, j, n, rel, rel * cur, past, len(t["ids"]), int(t["final"])])
        target.append(np.mean([sum(z) / 640 for z in a["intervals"]]))
        info.append([n, cur, j, rel, sum(e - s for s, e in a["intervals"]) / 320])
    X = np.array(features)
    Y = np.array(target)
    P = np.array(pred)
    U = np.array(info)
    fitted = np.zeros(len(Y))
    cols = [
        "last",
        "last_vad",
        "linear_whole",
        "linear_turn",
        "linear_prefix",
        "legacy_line_offline",
        "ridge",
    ]

    def hit(P):
        return np.array(
            [
                np.min(np.stack([np.maximum(s - row * 320, row * 320 - e) for s, e in a["intervals"]]), 0)
                <= 640
                for row, a in zip(P, data)
            ]
        )

    def clamp(P):
        return np.maximum(0, np.minimum(U[:, 0, None] - 1, np.round(P)))

    result = np.zeros(len(Y))
    winners = []
    for f in range(5):
        train = folds != f
        co = np.linalg.solve(X[train].T @ X[train] + np.eye(X.shape[1]), X[train].T @ Y[train])
        pred = clamp(np.c_[P, X @ co])
        score = hit(pred)
        b = average(score[train], talks[train]).argmax()
        result[~train] = score[~train, b]
        fitted[~train] = pred[~train, -1]
        winners.append(cols[b])
    P = clamp(np.c_[P, fitted])
    current = np.array([r["status"] == "current" for r in data])
    local = hit(np.maximum(P, (U[:, 0] - U[:, 1])[:, None]))
    return (
        result,
        U,
        dict(
            oof=average(result),
            winners=winners,
            overall=dict(zip(cols, average(hit(P)))),
            current=dict(zip(cols, average(local[current], talks[current]))),
        ),
    )


base, U, baseinfo = baseline()


def mismatch():
    rng = np.random.default_rng(seed)
    result = []
    for i, (n, cur, j, rel, width) in enumerate(U):
        # Cross-talk nearest neighbours; transfer relative center and keep recipient width.
        cost = np.abs(U - [n, cur, j, rel, width]) @ np.array([1 / 48, 1 / 48, 1, 5, 0.1])
        candidates = [k for k in np.argsort(cost) if talks[k] != talks[i] and cost[k] <= 5][:10]
        result.append(rng.choice(candidates, 100) if candidates else [])
    return result


wrong = mismatch()


def stats(P, idx):
    r = data[idx]
    n, cur, j, rel, width = U[idx]
    n, cur = int(n), int(cur)
    grid = np.arange(n) * 320
    M = P.sum(1)
    active = M > 1e-8
    peak = P.argmax(1)
    P = P / np.maximum(M[:, None], 1e-30)
    ds = np.array([np.where(grid < s, grid - s, np.maximum(grid - e, 0)) for s, e in r["intervals"]])
    distance = ds[np.abs(ds).argmin(0), np.arange(n)] / 16
    target = np.logical_or.reduce([(grid >= s) & (grid < e) for s, e in r["intervals"]])
    err = distance[peak]
    if len(wrong[idx]):
        centers = np.array(
            [
                (data[k]["intervals"][0][0] + data[k]["intervals"][-1][1]) / 640 / U[k, 0] * n
                for k in wrong[idx]
            ]
        )
        centers = np.clip(centers, width / 2, n - width / 2)
        mismatch_hit = (np.abs(centers[:, None] - peak) <= width / 2 + 2).mean(0) * active
    else:
        mismatch_hit = np.full(len(M), np.nan)
    top = np.partition(P, -2, axis=1)[:, -2:]
    localpeak = n - cur + P[:, -cur:].argmax(1)
    return dict(
        hit0=target[peak] & active,
        hit40=(np.abs(err) <= 40) & active,
        hit80=(np.abs(err) <= 80) & active,
        hit160=(np.abs(err) <= 160) & active,
        error=err,
        peak=peak,
        mismatch=mismatch_hit,
        lift=P[:, target].sum(1) - target.mean(),
        mass=M,
        history=M * P[:, : n - cur].sum(1),
        new=M * P[:, n - cur :].sum(1),
        entropy=-(P * np.log(np.maximum(P, 1e-38))).sum(1) / np.log(n),
        gap=top[:, 1] - top[:, 0],
        invalid=~active,
        local_hit=(np.abs(distance[localpeak]) <= 40) & (P[:, -cur:].sum(1) * M > 1e-8),
        end_bias=peak >= n - 3,
        random=np.full(len(M), np.mean(abs(distance) <= 40)),
    )


def read_a(a, offset):
    i, j = a["idx"], a["turn"]
    u, v = a["token"]
    A = np.load(out / f"att{i}_{j}.npy", mmap_mode="r")
    return A[:, u + offset : v + offset, :].mean(1)


def combine(A, groups):
    return np.stack([A[ix].mean(0) for ix in groups])


def movement(offset, groups=None):
    results = []
    for i, x in enumerate(stim):
        peaks = []
        for j in range(4):
            A = np.load(move / f"move{i}_{j}.npy")[offset]
            if groups is not None:
                A = combine(A, groups)
            peaks.append(A.argmax(1))
        results.append([(peaks[j] - peaks[0]) * 20 for j in [1, 2, 3]])
    p = np.array(results)
    s = np.array([r["sign"] for r in stim])[:, None, None] * np.array([100, 200])[None, :, None]
    g = np.array([talk(r) for r in stim])
    delta = p[:, :2]
    mae = np.abs(delta - s).mean(1)
    return (
        dict(
            move=average(mae, g),
            direction=average((delta * s > 0).mean(1), g),
            slope=average((delta * s).sum(1) / 50000, g),
            extension=average(abs(p[:, 2]), g),
        ),
        mae,
        g,
        p,
    )


def evaluate(offset, groups=None):
    rows = []
    for i, r in enumerate(data):
        a = read_a(r, offset)
        rows.append(stats(a if groups is None else combine(a, groups), i))
    metrics = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    metrics["gain"] = metrics["hit40"] - base[:, None]
    metrics["bias"] = metrics.pop("error")
    metrics["error"] = np.abs(metrics["bias"])
    summary = {k: average(v) for k, v in metrics.items() if k not in ("peak", "mismatch")}
    ok = np.array([len(z) > 0 for z in wrong])
    summary["mismatch"] = average(metrics["mismatch"][ok], talks[ok])
    summary["vs_mismatch"] = average(metrics["hit40"][ok] - metrics["mismatch"][ok], talks[ok])
    summary["micro"] = metrics["hit40"].mean(0)
    summary["median"] = np.median(metrics["error"], axis=0)
    summary["p90"] = np.percentile(metrics["error"], 90, axis=0)
    for key, mask in [
        ("history", np.array([a["status"] == "history" for a in data])),
        ("nonfinal", np.array([not tr[a["idx"]][a["turn"]]["final"] for a in data])),
    ]:
        summary[key + "_hit"] = average(metrics["hit40"][mask], talks[mask])
        if key == "history":
            summary["end_history"] = average(metrics["end_bias"][mask], talks[mask])
            summary["local_hit"] = average(metrics["local_hit"][~mask], talks[~mask])
    gains = np.array([average(metrics["gain"][folds == f], talks[folds == f]) for f in range(5)])
    for f in range(5):
        summary["fold" + str(f)] = gains[f]
        summary["rank" + str(f)] = np.argsort(np.argsort(-gains[f])) + 1
    summary["fold_gain"] = gains.mean(0)
    summary["wins"] = (gains > 0).sum(0)
    mov, mae, g, p = movement(offset, groups)
    return dict(**summary, **mov), metrics, mae, g, p


def choose(summary, metrics):
    order = sorted(
        range(H), key=lambda h: (-summary["fold_gain"][h], summary["move"][h], summary["p90"][h], h)
    )
    reasons = {}
    selected = []
    count = 0
    for h in order:
        if summary["wins"][h] < 4:
            reason = "folds"
        elif summary["vs_mismatch"][h] <= 0:
            reason = "mismatch"
        elif summary["move"][h] >= 150:
            reason = "movement"
        elif count >= 32:
            reason = "limit"
        else:
            count += 1
            reason = "candidate"
            for z in selected:
                corr = np.corrcoef(metrics["error"][:, h], metrics["error"][:, z])[0, 1]
                a, b = metrics["hit40"][:, h], metrics["hit40"][:, z]
                if corr > 0.9 and (a & b).sum() > 0.9 * (a | b).sum():
                    reason = "redundant"
                    break
            if reason == "candidate":
                selected.append(h)
        reasons[h] = reason
    return selected, reasons, order


def run():
    print("base", baseinfo, "valid mismatches", sum(len(z) > 0 for z in wrong))
    report = dict(baselines=baseinfo, anchors=len(data), talks=len(unique), seed=seed, not_frozen=True)
    legacy = json.loads(
        (d.parent / "en_zh_910b_20261208_r1/stage0_24npu_r2/top8_heads_zh.json").read_text()
    )["selected_heads"]
    with (d / "head_scores.tsv").open("w") as f:
        for offset, kind in enumerate(["predict", "readback"]):
            summary, m, _, _, _ = evaluate(offset)
            sel, reasons, order = choose(summary, m)
            if not offset:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow(["row", "layer", "head", "kv", "reason", *summary])
            for h in order:
                l, q = divmod(h, 32)
                writer.writerow([kind, l, q, q // 4, reasons[h], *[v[h] for v in summary.values()]])
            print(
                kind,
                Counter(reasons.values()),
                [
                    (divmod(h, 32), round(summary["hit40"][h], 3), round(summary["move"][h], 1))
                    for h in order[:5]
                ],
            )
            rng = np.random.default_rng(seed)
            groups = {f"k{k}": sel[:k] for k in (1, 4, 8, 16) if k <= len(sel)}
            groups.update(all=list(range(H)), legacy=[32 * l + q for l, q in legacy])
            groups.update({f"random{i}": rng.choice(H, 8, replace=False).tolist() for i in range(10)})
            summary, m, mae, g, p = evaluate(offset, list(groups.values()))
            candidates = {}
            for h, (name, heads) in enumerate(groups.items()):
                v = {k: float(z[h]) for k, z in summary.items() if not k.startswith("rank")}
                v["heads"] = [divmod(i, 32) for i in heads] if name != "all" else "all"
                v["gain_ci"] = boot(m["gain"][:, h], talks)
                v["movement_gain_ci"] = boot(150 - mae[:, h], g)
                if not name.startswith("random"):
                    print(
                        name,
                        [
                            round(v[k], 4)
                            for k in [
                                "hit40",
                                "history_hit",
                                "nonfinal_hit",
                                "move",
                                "slope",
                                "mass",
                                "mismatch",
                            ]
                        ],
                        v["gain_ci"],
                        v["movement_gain_ci"],
                    )
                candidates[name] = v
            report[kind] = dict(reasons=Counter(reasons.values()), candidates=candidates)
            np.savez(d / f"paired_{kind}.npz", **m, mae=mae, deltas=p)
    (d / "selected_heads.json").write_text(json.dumps(report, indent=2, default=float, allow_nan=False))


if __name__ == "__main__":
    run()

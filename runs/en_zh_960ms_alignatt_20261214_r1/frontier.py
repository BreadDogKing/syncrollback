import sys
from score import data, tr, read_a, boot
from visible import d, out, read, json
import numpy as np
import math

candidate = json.loads((d / "selected_heads.json").read_text())["readback"]["candidates"]["k8"]
heads = [l * 32 + h for l, h in candidate["heads"]]


def signal(a):
    prob = a.mean(axis=0)
    peaks = a.argmax(axis=-1)
    mass = float(prob.sum())
    mad = float(np.median(abs(peaks - np.median(peaks))))
    f = int(np.searchsorted(prob.cumsum(), 0.85 * mass) + 1) if mass > 1e-8 else None
    return mass, mad, f, int(prob.argmax())


reliable = []
for r in data:
    att = read_a(r, 1)[heads]
    _, _, _, peak = signal(att)
    if min(max(s - peak * 320, peak * 320 - e) for s, e in r["intervals"]) <= 640:
        u, v = r["token"]
        a = np.load(out / f"att{r['idx']}_{r['turn']}.npy", mmap_mode="r")[heads, u + 1 : v + 1]
        reliable.extend(
            [
                signal(a[:, i])
                for i in range(a.shape[1])
                if min(
                    max(s - a[:, i].mean(0).argmax() * 320, a[:, i].mean(0).argmax() * 320 - e)
                    for s, e in r["intervals"]
                )
                <= 640
            ]
        )
low = float(np.percentile([x[0] for x in reliable], 10))
high = float(np.percentile([x[1] for x in reliable], 90))


def actions(a, n, body):
    rows = [signal(a[:, i]) for i in body]
    valid = [f for m, h, f, p in rows if m >= low and h <= high and f is not None]
    unfiltered = [f for m, h, f, p in rows if f is not None]

    def estimate(rows):
        return float(np.quantile(rows[-3:], 0.8)) if rows else None

    F = estimate(valid)
    U = estimate(unfiltered)
    return dict(
        rows=rows,
        unknown=not valid,
        F=F,
        F_raw=U,
        attention=0 if F is None else min(35, math.ceil(n - F)),
        raw_attention=0 if U is None else min(35, math.ceil(n - U)),
        peak=min(35, n - 1 - rows[-1][3]) if rows else 0,
        guard=bool(rows and rows[-1][3] >= n - 4),
    )


def process():
    records = read("tail_labels")
    for r in records:
        i, j = r["idx"], r["turn"]
        t = tr[i][j]
        n = len(t["samples"])
        a = np.load(out / f"att{i}_{j}.npy", mmap_mode="r")[heads, 1:]
        body = [
            k
            for k, (q, p) in enumerate(zip(t["parts"], t["parts"][1:]))
            if any(s.isalnum() for s in p[len(q) :])
        ]
        r.update(actions(a, n, body))
        current = a[:, :, -48:].mean(0)
        q85 = [np.searchsorted(z.cumsum(), 0.85 * z.sum()) + 1 for z in current if z.sum() > 1e-8]
        r["q85"] = int(min(35, 48 - max(q85, default=0)))
        r["probe"] = t["probe"]["planned"]
        r["onset"] = t["onset"]["planned"]
        F = r["F"]
        activity = sum(v >= 0.5 for k, v in enumerate(t["vad"]) if F is not None and n - 48 + k >= F)
        snap = sorted(
            (abs(z + n - 48 - F), z + n - 48)
            for z in t["candidates"]
            if F is not None and abs(z + n - 48 - F) <= 4
        )
        target = snap[0][1] if snap else F
        r["translation"] = min(35, math.ceil(n - target)) if activity >= 4 else 0
        r["joint"] = max(r["translation"], r["probe"])
        r["reason"] = (
            "fallback" if F is None else "low_activity" if activity < 4 else "snap" if snap else "quantile"
        )
        empty = 0
        for p in tr[i][: j + 1][::-1]:
            if p["ids"]:
                break
            empty += 1
        r["features"] = [j + 1, sum(v >= 0.5 for v in t["vad"]), len(t["accepted"]), empty]
    # Out-of-talk length and detection baselines. Fit only on visible features.
    X = np.array([r["features"] for r in records], float)
    Y = np.array([r["raw"] if r["raw"] is not None else -1 for r in records])
    G = np.array([r["talk"] for r in records])
    for talk_id in set(G):
        mask = (G != talk_id) & (Y >= 0)
        std = X[mask].std(0) + 1e-6
        Z = np.c_[np.ones(len(X)), (X - X[mask].mean(0)) / std]
        z = Z[mask]
        coef = np.zeros(z.shape[1])
        reg = np.eye(z.shape[1])
        reg[0, 0] = 0
        for _ in range(20):
            p = 1 / (1 + np.exp(-z @ coef))
            coef -= np.linalg.solve(
                z.T @ (z * (p * (1 - p))[:, None]) + reg, z.T @ (p - (Y[mask] > 0)) + reg @ coef
            )
        pos = mask & (Y > 0)
        beta = np.linalg.solve(Z[pos].T @ Z[pos] + reg, Z[pos].T @ Y[pos])
        for i in np.flatnonzero(G == talk_id):
            records[i]["length"] = int(np.clip(round(Z[i] @ beta), 1, 35)) if Z[i] @ coef >= 0 else 0
    with (d / "frontier_audit.jsonl").open("w") as f:
        for r in records:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
    comp = np.array([x["category"] == "complete" for x in records])
    valid = Y >= 0
    pos = Y > 0
    neg = Y == 0
    rows = {}

    def desc(x):
        return [float(np.mean(x)), float(np.median(x)), float(np.percentile(x, 90))]

    def scores(a):
        tp = int((pos & (a > 0)).sum())
        fp = int((neg & (a > 0)).sum())
        fn = int(pos.sum() - tp)
        return dict(
            total=int(a.sum()),
            budget=float(a.mean()),
            tp=tp,
            fp=fp,
            fn=fn,
            tn=int(neg.sum() - fp),
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, tp + fn),
            f1=2 * tp / max(1, 2 * tp + fp + fn),
            full=int((a[pos] >= Y[pos]).sum()),
            partial=int(((a[pos] > 0) & (a[pos] < Y[pos])).sum()),
            none=fn,
            complete=int((a[comp] >= Y[comp]).sum()),
            detect=int((a[comp] > 0).sum()),
            waste=float(a[neg].mean()),
            error=desc(abs(a[valid] - Y[valid])),
            positive_error=desc(abs(a[pos] - Y[pos])),
            clipped=desc(abs(a[valid] - np.minimum(35, Y[valid]))),
            under=desc(np.maximum(0, Y[valid] - a[valid])),
            over=desc(np.maximum(0, a[valid] - Y[valid])),
        )

    for key in [
        "length",
        "probe",
        "onset",
        "peak",
        "q85",
        "raw_attention",
        "attention",
        "translation",
        "joint",
    ]:
        a = np.array([r[key] for r in records])
        b = np.diff(np.arange(len(a) + 1) * a.sum() // len(a))
        rows[key] = dict(
            scores(a),
            fixed=scores(b),
            complete_gain=boot((a[comp] >= Y[comp]) * 1.0 - (b[comp] >= Y[comp]), G[comp], False),
            budget_gap=boot(a - b, G, False),
        )
        print(
            key,
            [rows[key][k] for k in ["total", "tp", "fp", "full", "complete", "detect", "waste"]],
            rows[key]["fixed"]["full"],
            rows[key]["fixed"]["complete"],
        )
    result = dict(
        low=low,
        high=high,
        n_calibration=len(reliable),
        unknown=sum(x["unknown"] for x in records),
        empty=sum(x["empty"] for x in records),
        cases=len(records),
        cap=int(sum(Y > 35)),
        out_of_chunk=int(sum(Y > 48)),
        positive=int(pos.sum()),
        negative=int(neg.sum()),
        guard=sum(r["guard"] for r in records),
        methods=rows,
    )
    print({k: v for k, v in result.items() if k != "methods"})
    for r in records:
        if r["category"] == "complete":
            print(
                r["key"],
                r["raw"],
                r["F"],
                r["attention"],
                r["translation"],
                r["joint"],
                r["probe"],
                r["length"],
            )
    (d / "frontier_metrics.json").write_text(json.dumps(result, indent=2))


def control():
    folder = d / "control_r1/npu_run"
    records = json.loads((folder / "meta.json").read_text())
    for j, r in enumerate(records):
        a = np.load(folder / f"cf{j}.npy")[heads]
        r.update(actions(a, a.shape[-1], range(a.shape[1])))
    (d / "controls.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    for k in range(0, len(records), 6):
        print(records[k]["idx"], [(r["attention"], r["raw_attention"]) for r in records[k : k + 6]])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        control()
    else:
        process()

from score import boot
from visible import read
import numpy as np
from export_metrics import save

rows = read("frontier_audit")


def scale(values, target):
    values = np.asarray(values)
    assert np.count_nonzero(values) * 35 >= target
    lo, hi = 0.0, 36.0
    for _ in range(80):
        mid = (hi + lo) * 0.5
        if np.minimum(35, values * mid).sum() < target:
            lo = mid
        else:
            hi = mid
    # Cumulative allocation with half-up phase, no rank based on text or labels.
    return np.diff(np.floor(np.r_[0, np.cumsum(np.minimum(35, values * hi))] + 0.5)).astype(int)


results = {}
G = np.array([r["talk"] for r in rows])
Y = np.array([r["raw"] if r["raw"] is not None else -1 for r in rows])
comp = np.array([r["category"] == "complete" for r in rows])
for budget in [850, 1200, 1800, 2107, 2338]:
    methods = {
        k: scale([x[k] for x in rows], budget)
        for k in ["probe", "length", "onset", "attention", "joint", "peak", "q85"]
    }
    methods["fixed"] = np.diff(np.arange(len(Y) + 1) * budget // len(Y))
    table = {}
    for key, a in methods.items():
        assert a.sum() == budget
        table[key] = dict(
            full=int(sum((a >= Y) & (Y > 0))),
            complete=int(sum((a >= Y) & comp)),
            waste=float(a[Y == 0].mean()),
            budget=int(sum(a)),
            joint_gain=boot(((methods["joint"] >= Y) * 1.0 - (a >= Y))[comp], G[comp], False),
            budget_gap=boot(methods["joint"] - a, G, False),
        )
    results[budget] = table
    print(budget, [(k, v["full"], v["complete"], round(v["waste"], 1)) for k, v in table.items()])
save("matched_coverage.json", results)

"""Reproduce talk-paired Hit@40 intervals and check the aggregate ledgers."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def verify():
    summary = json.loads((HERE/"archive_summary_r4.json").read_text())
    names = list(summary["heads"])
    ref = names.index("Legacy-K8")+1
    o = summary["overlap"]
    assert o["decode"]+o["asr_only"] == o["overlap"] == 46
    assert o["mixed"]-o["overlap"] == o["clean"] == 1495 and o["overlap_talks"] == 34
    for n, eighth in [(1541,(21,10)), (1495,(13,29))]:
        with (HERE/f"ranking_{n}.tsv").open() as f:
            r = list(csv.DictReader(f, delimiter="\t"))
        assert len(r) == 1152 == len({(x["layer"],x["head"]) for x in r})
        assert [int(x["rank"]) for x in r] == list(range(1,1153))
        assert all(float(a["mean_ts"]) >= float(b["mean_ts"]) for a,b in zip(r,r[1:]))
        assert (int(r[7]["layer"]), int(r[7]["head"])) == eighth
    for key, n in [("current",139), ("history",40)]:
        table = np.asarray(summary[key])
        assert table[:,0].sum() == n and (table[:,1:] <= table[:,:1]).all()
        size = len(table)
        indices = np.random.default_rng(20261216).integers(size, size=(2000,size))
        samples = table[indices].sum(axis=1)
        for k, name in enumerate(names, 1):
            h = summary["heads"][name]
            assert len(h["calibration"]) == 5 and all(a == round(b*.9) for a,b in h["calibration"])
            x = h[key]
            assert x["talks"] == size and x["n"] == n and table[:,k].sum() == x["hit"] <= x["kept"] <= n
            for field, other in [("rate", None), ("vs_legacy", ref)]:
                y = samples[:,k] - (samples[:,other] if other else 0)
                point = (table[:,k].sum()-(table[:,other].sum() if other else 0))/n
                expected = [point, *np.quantile(y/samples[:,0], [.025,.975])]
                np.testing.assert_allclose(expected, x[field], rtol=0, atol=1e-12)
    c = summary["coverage"]
    coord = c["coordinate_only"]
    assert (coord["total"], coord["complete"]["full"], coord["covered"]["triggered"]) == (2415, 3, 7)
    assert {"L2_Ch0", "L3_Ch0"} <= c["levels"].keys() and 0 < c["extra_splits"] <= 120
    groups = dict(partial=50, mixed=43, complete=10, covered=13, unknown=4)
    for name, level in c["levels"].items():
        assert level["total"] == sum(level[k]["frames"] for k in groups)
        assert all(level[k]["n"] == n and level[k]["frames"] <= n*35 for k,n in groups.items())
        assert level["mixed"]["reachable"] == 17 and level["complete"]["reachable"] == 3
        if name != "last":
            c2_full = c["levels"]["C2"]["partial"]["full"]
            assert level["partial"]["full"] >= c2_full and not level["partial"]["lost_vs_c2"]
        print(name, level["total"], level["covered"]["triggered"], level["complete"]["full"])
    assert c["levels"]["L0"]["covered"]["triggered"] == 13
    for item in c["empty"].values():
        assert sum(item[k]["n"] for k in groups) == 30
    assert c["empty"]["L3_E1"]["total"]-c["empty"]["L3"]["total"] == (
        c["levels"]["L3_E1"]["total"]-c["levels"]["L3"]["total"])
    print("VERIFIED", len(names), "groups, 179 anchors, 120 cuts, 30 empty turns")


if __name__ == "__main__":
    verify()

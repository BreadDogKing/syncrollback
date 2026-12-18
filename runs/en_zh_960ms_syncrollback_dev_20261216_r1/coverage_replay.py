"""Stage 1 no-retain replay. Outputs remain local except aggregate counts."""
from collections import Counter
import json
import argparse

import numpy as np

from archive import HERE, OLD, dump, load_archive, rows
from heads import LEGACY
from stage01.alignatt_frontier import replay_frontiers
from stage01.archive_coverage import association, budget, empty_extension, mfa_segments, online_segments, suffix, units


def compute(level, spans, history, n, a, empty, vad, onset, half, gamma=1., *, midpoint="peak"):
    states, confidence = [], []
    for span in spans:
        state, value = association(span, history, soft=level == "L3", gamma=gamma, midpoint=midpoint)
        states.append((*span[:2], state))
        confidence.append(value)
    start, gaps = suffix(states, n)
    assert 0 <= start <= n
    e0 = 0 if empty else n-start
    e1, reason = empty_extension(states, vad, onset, half) if empty else (e0, "body")
    return dict(states=states, confidence=confidence, interior_gap=gaps, reason=reason,
                E0=budget(a, e0), E1=budget(a, e1), T0=e0, T1=e1)


def fixed_offset(total, labels):
    # Each cumulative floor can change only at a multiple of 1/N.
    n = len(labels)
    profiles = []
    for offset in range(n):
        alloc = np.diff((np.arange(n+1)*total+offset)//n)
        assert alloc.sum() == total
        profiles.append([sum(r["category"] == kind and v >= r["raw"] for r, v in zip(labels, alloc))
                         for kind in ("partial", "mixed", "complete")])
    z = np.array(profiles)
    return [[int(x.min()), int(x.max())] for x in [z.sum(1), *z.T]]


def summary(values, labels):
    def group(kind):
        sub = [(r, v) for r, v in zip(labels, values, strict=True) if r["category"] == kind]
        hit = [(r, v) for r, v in sub if r["raw"] and v >= r["raw"]]
        return dict(n=len(sub), frames=sum(v for _, v in sub), triggered=sum(v>0 for _, v in sub),
                    full=len(hit), reachable=sum(0 < (r["raw"] or 0) <= 35 for r, _ in sub),
                    lost_vs_c2=sum(v < r["raw"] <= r["probe"] for r, v in sub if r["raw"]))
    assert all(0 <= v <= 35 for v in values)
    return dict(total=sum(values), fixed_range=fixed_offset(sum(values), labels),
                **{k:group(k) for k in ("partial", "mixed", "complete", "covered", "unknown")})


def replay(panel, turns, audio, labels, channels, *, coordinate_only=False):
    params = json.loads((OLD/"frontier_metrics.json").read_text())
    low, high = params["low"], params["high"]
    head_ids = [l*32+h for l, h in LEGACY]
    results = []
    for r in labels:
        i, j = r["idx"], r["turn"]
        t = turns[i,j]
        assert not t["final"] and not t["sl"]["received"]
        total = len(t["samples"])
        local_n = t["sl"]["frames"]
        a = t["probe"]["planned"]
        assert t["probe"]["edge"] >= 0 and (a > 0) == (t["probe"]["edge"] >= .5)
        assert a == r["probe"] and total*320 == r["cut"] and r["empty"] == (not t["ids"])
        current = audio[i,j][head_ids]
        body = [k for k,(x,y) in enumerate(zip(t["parts"], t["parts"][1:]))
                if any(s.isalnum() for s in y[len(x):])]
        base = replay_frontiers(current, body, low, high, t["vad"], t["candidates"], a)
        assert base["q85"]["joint"] == r["joint"]
        assert base["q85"]["front"] is None or base["q85"]["front"] == r["F"]
        assert total == (j+1)*48 and local_n == 48
        histories, vad, onset, edge = [], [], set(), []
        for k in range(j+1):
            prior = turns[i,k]
            pk = audio[i,k][head_ids]
            histories.append((units(pk, prior["parts"], low, high), []))
            vad.extend(prior["vad"])
            onset.update(k*48 + x for x in prior["candidates"])
            edge.extend(channels[i,k]["edge"][:-1] + [prior["probe"]["edge"]])
        assert len(vad) == len(edge) == total
        full_history = []
        for batch, changed in histories:
            padded = []
            for unit in batch:
                distribution = np.pad(unit.distribution, (0, total-len(unit.distribution)))
                from stage01.archive_coverage import Unit
                padded.append(Unit(distribution, unit.weight, unit.peak))
            full_history.append((padded, changed))
        start_frame = j*48
        start_sample = t["sl"]["start"]
        assert start_sample//320 == start_frame and total == start_frame+local_n
        mfa = mfa_segments(panel[i]["word_intervals"], total)
        online = online_segments(vad, onset, edge)
        for spans in (mfa, online):
            assert all(0 <= x < y <= total for x, y, _ in spans)
        args = (full_history, total, a, r["empty"], vad, onset, edge[-1] >= .5)
        options = {"midpoint":"mass_r2" if coordinate_only else "peak"}
        l1 = compute("L1", mfa, *args, **options)
        l2 = compute("L2", online, *args, **options)
        l3 = [compute("L3", online, *args, gamma=g, **options) for g in (1., .7, .5)]
        assert l3[0] == l3[1] == l3[2]
        assert all(obj["E0"][-1] >= a for obj in (l1, l2, l3[0]))
        item = dict(key=r["key"], L0=base, L1=l1, L2=l2, L3=l3[0])
        if not coordinate_only:
            # Original extracted Ch0 maxima only. Never infer a peak from the budget.
            peak = t["probe"]["peak"]
            if peak is not None:
                assert peak in t["candidates"] and not t["probe"]["fallback"]
                peak += start_frame
            split = online_segments(vad, onset, edge, split_peak=peak)
            item["extra_split"] = split != online
            for level in ("L2", "L3"):
                item[level+"_Ch0"] = compute(level, split, *args)
        for key, decision in item.items():
            if key.startswith(("L1","L2","L3")):
                assert decision["E0"][-1] >= a
                assert all(0 <= x < y <= total for x,y,_ in decision["states"])
        results.append(item)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coordinate-only", action="store_true")
    coord = parser.parse_args().coordinate_only
    panel, turns, audio = load_archive()
    labels = rows(OLD/"frontier_audit.jsonl")
    assert Counter(r["category"] for r in labels) == dict(partial=50, mixed=43, complete=10, covered=13, unknown=4)
    assert sum(r["empty"] for r in labels) == 30
    data = rows(HERE/"cpu_c2.jsonl")
    channels = {(r["idx"], r["turn"]):r for r in data}
    assert len(data) == len(channels) == len(labels) == 120, (len(data), len(channels), len(labels))
    drifts = np.asarray([[x["edge"][-1], turns[k]["probe"]["edge"]] for k, x in channels.items()])
    report = dict(edge_flips=int(np.sum((drifts[:, 0]>=.5) != (drifts[:, 1]>=.5))),
                  max_delta=float(np.max(np.abs(drifts[:, 0]-drifts[:, 1]))))
    result = replay(panel, turns, audio, labels, channels, coordinate_only=coord)
    plans = {"C2":[r["probe"] for r in labels], "L0":[x["L0"]["q85"]["joint"] for x in result],
             "last":[x["L0"]["last"]["joint"] for x in result]}
    for level in ("L1", "L2", "L3"):
        plans[level] = [x[level]["E0"][-1] for x in result]
    plans["L3_E1"] = [x["L3"]["E1"][-1] for x in result]
    if not coord:
        report["extra_splits"] = sum(r["extra_split"] for r in result)
        for level in ("L2_Ch0", "L3_Ch0"):
            plans[level] = [x[level]["E0"][-1] for x in result]
    assert sum(plans["L0"]) == 2338
    report["levels"] = {key:summary(plan, labels) for key, plan in plans.items()}
    assert report["levels"]["L0"]["covered"]["triggered"] == 13
    empty = [i for i, r in enumerate(labels) if r["empty"]]
    report["empty"] = {key:summary([plans[key][i] for i in empty], [labels[i] for i in empty])
                       for key in ("L3", "L3_E1")}
    if coord:
        # Match the r3 receipt ordering for historical gaps.
        for row in result:
            for key in ("L1","L2","L3"):
                row[key]["interior_gap"].reverse()
    else:
        report["coordinate_only"] = json.loads((HERE/"coverage_coord_r3.json").read_text())["levels"]["L1"]
    version = "coord_r3" if coord else "r4"
    dump(f"private_replay_{version}.json", result)
    dump(f"coverage_{version}.json", report)
    for k, item in report["levels"].items():
        print(k, item["total"], item["partial"]["full"], item["mixed"]["full"], item["complete"]["full"],
              item["covered"]["triggered"], item["covered"]["frames"], item["fixed_range"][0])


if __name__ == "__main__":
    main()

"""Stage 1 no-retain replay. Outputs remain local except aggregate counts."""
from collections import Counter
import json
import math

import numpy as np

from archive import HERE, OLD, dump, load_archive, rows
from heads import LEGACY
from stage01.alignatt_frontier import replay_frontiers
from stage01.archive_coverage import association, budget, empty_extension, mfa_segments, online_segments, suffix, units


def compute(level, spans, history, n, a, empty, vad, onset, half, gamma=1.):
    states, confidence = [], []
    for span in spans:
        state, value = association(span, history, soft=level == "L3", gamma=gamma)
        states.append((*span[:2], state))
        confidence.append(value)
    start, gaps = suffix(states, n)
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


def replay(panel, turns, audio, labels, channels):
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
        mfa = [(x+start_frame, y+start_frame, opened) for x,y,opened in
               mfa_segments(panel[i]["word_intervals"], total) if x < total and y > start_frame]
        global_online = online_segments(vad, onset, edge)
        online = [span for span in global_online if span[1] > start_frame]
        args = (full_history, total, a, r["empty"], vad, onset, edge[-1] >= .5)
        l1 = compute("L1", mfa, *args)
        l2 = compute("L2", online, *args)
        l3 = [compute("L3", online, *args, gamma=g) for g in (1., .7, .5)]
        assert l3[0] == l3[1] == l3[2]
        assert all(obj["E0"][-1] >= a for obj in (l1, l2, l3[0]))
        results.append(dict(key=r["key"], L0=base, L1=l1, L2=l2, L3=l3[0]))
    return results


def main():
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
    result = replay(panel, turns, audio, labels, channels)
    plans = {"C2":[r["probe"] for r in labels], "L0":[x["L0"]["q85"]["joint"] for x in result],
             "last":[x["L0"]["last"]["joint"] for x in result]}
    for level in ("L1", "L2", "L3"):
        plans[level] = [x[level]["E0"][-1] for x in result]
    plans["L3_E1"] = [x["L3"]["E1"][-1] for x in result]
    assert sum(plans["L0"]) == 2338
    report["levels"] = {key:summary(plan, labels) for key, plan in plans.items()}
    assert report["levels"]["L0"]["covered"]["triggered"] == 13
    empty = [i for i, r in enumerate(labels) if r["empty"]]
    report["empty"] = {key:summary([plans[key][i] for i in empty], [labels[i] for i in empty])
                       for key in ("L3", "L3_E1")}
    dump("private_replay_r2.json", result)
    dump("coverage_r2.json", report)
    for k, item in report["levels"].items():
        print(k, item["total"], item["partial"]["full"], item["mixed"]["full"], item["complete"]["full"],
              item["covered"]["triggered"], item["covered"]["frames"], item["fixed_range"][0])


if __name__ == "__main__":
    main()

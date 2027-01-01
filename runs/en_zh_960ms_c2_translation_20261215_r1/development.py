"""Closed-loop development ablations on the frozen real Whisper windows."""
from collections import Counter
from pathlib import Path
import json
import torch
import sys
from acoustic import read
from stage01.causal_replay import replay, summary, decision
from stage01.run_stage1_streaming import load_probe_checkpoint

root = Path(__file__).resolve().parent
old = root.parent/"en_zh_960ms_3track_20261214_r1"
out = root/("budget_only" if "--budget-only" in sys.argv else "development")
out.mkdir(mode=0o700)


def save(name, obj):
    with (out/name).open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2)


def load(path):
    return torch.load(path, map_location="cpu",weights_only=True)


class Cache:
    """All windows are resident and immutable. Cache by exact raw tensor slice."""
    def __init__(self):
        self.detector = load_probe_checkpoint(old/"train_r1/npu_run/C2.pt",torch.device("cpu"))
        self.outputs = {}

    def predict_probs(self, x):
        key = x.data_ptr(), tuple(x.shape), tuple(x.stride())
        if key not in self.outputs:
            self.outputs[key] = self.detector.predict_probs(x)
        return self.outputs[key]


def silence(rows):
    result = {}
    for k in ("near","deep"):
        group = [x for x in rows if x["category"]=="silence" and
                 ("near" if min(abs(t-x["cut"]) for w in spans[x["id"]] for t in w)<=960 else "deep")==k]
        result[k] = [sum(x["received"]>0 for x in group),len(group),sum(x["received"] for x in group)]
    return result


def analyze(rows):
    partial = []
    for x in rows:
        if x["main"] and x["coverage"]=="partial":
            error = x["peak_sample"]-x["start"] if x["peak"] is not None else None
            missing = x["required"]-x["received"]
            peaklist = [(x["slice_start"]+320*i-x["start"],p) for i,p in x["candidates"]]
            reason = ("over_cap" if x["required"]>35 else "fallback" if x["fallback"] else
                      "late_1_2" if missing<=2 else "later_peak" if any(abs(s)<=640 for s,p in peaklist[:-1])
                      else "late_other")
            partial.append(dict(x,error_ms=None if error is None else error/16,missing=missing,
                                peaks_relative_samples=peaklist,reason=reason))
    save("partial.json",partial)
    save("partial_summary.json",dict(causes=Counter(x["reason"] for x in partial),
                                    missing=Counter(x["missing"] for x in partial)))
    edges = Counter()
    for x in rows:
        if x["category"]=="word" and not x["main"]:
            a = x["cut"]-x["start"]<=320
            b = x["end"]-x["cut"]<=320
            kind = "both" if a and b else "onset" if a else "offset"
            edges[kind+":"+x["coverage"]] += 1
    save("edges.json",dict(edge=edges,silence=silence(rows)))


def run(name, policy, **kwargs):
    rows = replay(data,lambda r:windows[r["id"]],probe,policy,**kwargs)
    stats = summary(rows)
    assert len(rows)==2272 and stats["positive"]==1566
    if name=="probe_0.5":
        before = read(old/"natural_dev/C2.jsonl")
        assert all((x["id"],x["cut"],x["received"])==(y["id"],y["cut"],y["received"])
                   for x,y in zip(before,rows,strict=True))
        analyze(rows)
    if policy in ("probe","onset"):
        fixed = replay(data,lambda r:windows[r["id"]],None,"fixed",total=stats["total"])
        stats["matched_fixed"] = summary(fixed)["coverage"]["full"]
    points[name]=dict(strict=stats, all_words=summary(rows,False))
    print(name,stats["total"],stats["coverage"]["full"],stats.get("matched_fixed"),stats["silence"]["retained"])
    with (out/f"{name}.jsonl").open("x") as f:
        for x in rows:
            print(json.dumps(x,allow_nan=False),file=f)


data = read(old/"input/dev.jsonl")
spans = {x["id"]:x["word_intervals"] for x in data}
windows = {r["id"]:load(old/"dev_r1/npu_run"/(r["id"]+".pt")) for r in data}
fresh = load(root/"fresh_r1/npu_run/fresh.pt")
for r in data:
    if r["id"] in fresh:
        end = r["samples"]
        windows[r["id"]][end,max(0,end-end%15360-240000),"fresh"] = fresh[r["id"]]
probe = Cache()
points = {}
if "--budget-only" in sys.argv:
    target = 16121
    lo,hi = .9,.97
    for step in range(8):
        trigger = (lo+hi)/2
        name = f"onset_{trigger}"
        run(name,"onset",trigger=trigger)
        total = points[name]["strict"]["total"]
        if total==target:
            break
        if total>target:
            lo=trigger
        else:
            hi=trigger
    save("curve.json",points)
    sys.exit()
for policy in ("probe","onset"):
    for v in (.5,.01,.1,.3,.7,.9,.97,.99,.999):
        run(f"{policy}_{v}",policy,trigger=v,diagnostics=v==.5)
for margin in (2,3):
    run(f"margin_{margin}","probe",margin=margin)
for n in (0,2,4,6,8,10,12,16,20,24,28,35):
    run(f"fixed_{n}","fixed",total=2272*n)
    run(f"vad_{n}","vad",vad_frames=n)
for n in (8,17,35):
    run(f"mfa_{n}","mfa",mfa_cap=n)
save("curve.json",points)
all_cuts = [c for r in data for c in r["cuts"]]
save("oracle_demand.json",dict(cuts=len(all_cuts),total=sum(c["required"] for c in all_cuts),
                              over_cap=sum(c["required"]>35 for c in all_cuts)))
stress = []
for item in read(old/"stress.jsonl"):
    raw = windows[item["id"]][item["cut"],0]
    u = decision(probe,raw,diagnostics=True)
    v = decision(probe,raw,"onset",diagnostics=True)
    assert v["candidates"]==u["candidates"]
    stress.append(dict(**item,c2=u["planned"],onset=v["planned"],vad=v["vad"]))
save("stress.json",stress)
save("stress_summary.json",{kind:{k:sum(bool(x[k]) for x in stress if x["kind"]==kind)
                                for k in ("c2","onset","vad","cut")} for kind in ("before","after","end","silent")})

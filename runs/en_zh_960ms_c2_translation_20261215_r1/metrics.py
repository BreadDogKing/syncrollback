"""Per-group scorecard with character LAAL and physical, not detector-defined, cuts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
import numpy as np
from stage01.sft_v2_eval import omni_data, omni_scoring, BLEU, CHRF, _nonspace
from collect import read
from timing import timing


def latency(row, ref):
    ins = row["instance"]
    pred = ins["prediction"]
    assert len(_nonspace(pred))==len(ins["elapsed"])==len(ins["delays"])
    cu,ca = [],[]
    prev = 0
    for i,t in enumerate(row["turns"]):
        end = t["end_sample"]/16
        assert abs(end-t["chunk_end_ms"])<1e-4
        prev = max(prev,end)+t["turn_compute_ms"]
        size = len(_nonspace(t["accepted_text"]))
        cu += [end]*size
        ca += [prev]*size
    assert np.allclose(cu,ins["delays"],rtol=0,atol=1e-5)
    assert np.allclose(ca,ins["elapsed"],rtol=0,atol=.0051*len(row["turns"]))
    if not cu:
        return {}
    sample = omni_data.Instance(prediction=pred,reference=_nonspace(ref),latency_unit="char",
                                source_length=ins["source_length"],emission_cu=ins["delays"],emission_ca=ins["elapsed"])
    return dict(cu_laal=omni_scoring.LAALScorer(False).compute(sample),
                ca_laal=omni_scoring.LAALScorer(True).compute(sample),
                cu_emit=mean(ins["delays"]),ca_emit=mean(ins["elapsed"]))


def summarize(rows, refs, scores):
    hyps = [r["instance"]["prediction"] for r in rows]
    targets = [refs[r["id"]]["target_text"] for r in rows]
    result = dict(n=len(rows),empty=sum(not x.strip() for x in hyps),
                  bleu=BLEU(tokenize="zh").corpus_score(hyps,[targets]).score,
                  chrf=CHRF().corpus_score(hyps,[targets]).score,
                  ratio=sum(len(_nonspace(h)) for h in hyps)/sum(len(_nonspace(t)) for t in targets))
    if scores is not None:
        result["xl"] = mean(scores[r["arm"]+":"+r["id"]]["score"] for r in rows)
    times = timing(rows)
    result.update({k:times[k] for k in ("rtf","p95","peak_ms","turns")})
    lag = [latency(row,ref) for row,ref in zip(rows,targets,strict=True)]
    result.update({k:mean(r[k] for r in lag if r) for k in ("cu_laal","ca_laal","cu_emit","ca_emit")})
    cuts = [c for r in rows for c in r["ledger"]["cuts"]]
    turns = [t for r in rows for t in r["turns"]]
    total = sum(x["received"] for x in cuts)
    assert total==sum(t["actual_resubmitted_old_frames"] for t in turns)
    result.update(total=total,cuts=len(cuts),average=total/len(cuts),ms=20*total/len(cuts),
                  final=sum(t["actual_resubmitted_old_frames"] for t in turns if t["is_final_turn"]),
                  cap=sum(t["stop_reason"]!="eos" for t in turns),
                  left_samples=sum(t["whisper_left_context"] for t in turns),
                  rounding=Counter(t["rounding_samples"] for t in turns if t["is_final_turn"]))
    result["eos"] = {}
    def bucket(t):
        if t["is_final_turn"]:
            return "short" if t["end_sample"]-t["new_start_sample"]<15360 else "final_full"
        n = t["num_audio_frames_in_turn"]
        if not 48<=n<=83:
            raise ValueError("Unexpected input length")
        return "48" if n==48 else "49-60" if n<=60 else "61-83"
    for kind in ("48","49-60","61-83","short","final_full"):
        sub = [t for t in turns if bucket(t)==kind]
        result["eos"][kind] = [sum(t["immediate_eos_wait"] for t in sub),len(sub)]
    result["coverage"] = {}
    for k in ("strict","all"):
        result["coverage"][k] = Counter(x["coverage"] for x in cuts if x["main"] or
                                        (k=="all" and x["category"]=="word"))
    negatives = {"boundary":[],"near":[],"deep":[],"silence":[]}
    for row in rows:
        edges = [t for pair in refs[row["id"]]["word_intervals"] for t in pair]
        for i,x in enumerate(row["ledger"]["cuts"]):
            if x["category"]=="word":
                continue
            negatives[x["category"]].append(x["received"])
            if x["category"]=="silence":
                close = min(abs(x["cut"]-t) for t in edges)<=960
                negatives["near" if close else "deep"].append(x["received"])
    result["negative"] = {k:dict(n=len(v),held=sum(a>0 for a in v),frames=sum(v),
                                 share=sum(v)/total if total else None) for k,v in negatives.items()}
    return result


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    refs = {r["id"]:r for r in read(root/"locked/manifest.jsonl")}
    rows = read(root/"verified.jsonl")
    scores = None
    if len(sys.argv)>1:
        path = root/sys.argv[1]/"npu_run"
        assert "COMPLETE quality" in (path/"run.log").read_text()
        info = json.loads((path/"summary.json").read_text())
        assert info["input_sha256"]==hashlib.sha256((root/"xl_input.jsonl").read_bytes()).hexdigest()
        scores = json.loads((path/"scores.json").read_text())
        assert set(scores)=={r["arm"]+":"+r["id"] for r in rows}
    results = {}
    for g in ("natural","hard"):
        results[g] = {}
        empty_ids = {r["id"] for r in rows if r["group"]==g and not r["instance"]["prediction"].strip()}
        for arm in ("zero","c2","fixed","mfa","fixed_mfa"):
            sub = [r for r in rows if r["arm"]==arm and r["group"]==g]
            if not sub:
                continue
            assert len(sub)==30
            metrics = summarize(sub, refs, scores)
            comparable = [latency(row,refs[row["id"]]["target_text"]) for row in sub if row["id"] not in empty_ids]
            metrics["common_lag"] = dict(n=len(comparable),**{k:mean(r[k] for r in comparable)
                                        for k in ("cu_laal","ca_laal","cu_emit","ca_emit")})
            results[g][arm] = metrics
            print(g,arm,metrics["total"],metrics["coverage"]["strict"],metrics.get("xl"))
    with (root/("metrics.json" if scores else "without_xl.json")).open("x") as f:
        json.dump(results,f,ensure_ascii=False,indent=2,allow_nan=False)

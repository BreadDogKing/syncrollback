"""Recompute development aggregates and optional paired cluster intervals."""
from itertools import combinations
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parent

def read(name):
    return json.loads((ROOT/name).read_bytes())

def close(a,b):
    assert math.isclose(a,b,abs_tol=1e-8),(a,b)

def bootstrap(a,b,na,nb,ci):
    import numpy as np
    draw=np.random.default_rng(20261229).integers(len(a),size=(10000,len(a)))
    na=np.array(na)[draw].sum(1);nb=np.array(nb)[draw].sum(1)
    keep=(na>0)&(nb>0)
    samples=np.array(a)[draw].sum(1)[keep]/na[keep]-np.array(b)[draw].sum(1)[keep]/nb[keep]
    for x,y in zip(np.quantile(samples,[.025,.975]),ci,strict=True):close(x,y)

def verify(bootstrap_only):
    data=read("dev_matrix_summary.json")
    cells=data["matrix"]
    assert len(cells)==13
    count=0
    for arm in cells.values():
        for split in ("acl60_dev","mustc_dev"):
            for p in ("fa","vec"):
                for m in ("xl","xxl"):
                    r=arm[split][f"{p}_{m}"]; ts=list(r["per_talk"].values())
                    groups="atoms" if p=="fa" else "groups"
                    assert len(ts)==(5 if split=="acl60_dev" else 3) and sum(t[groups] for t in ts)==r[groups]
                    for v,n,d in (("raw","raw",groups),("Z","Z",groups),("W","W","ref_chars_total")):
                        close(r[v],sum(t[n]*t[d] for t in ts)/sum(t[d] for t in ts))
                    count+=1
    ci_count=0
    for name,pair in data["paired"].items():
        a,b=name.split(" - ")
        for split,row in pair.items():
            left,right=cells[a][split],cells[b][split]
            for proto in ("fa","vec"):
                qa,qb=left[f"{proto}_xxl"],right[f"{proto}_xxl"]
                ta,tb=qa["per_talk"],qb["per_talk"]
                assert set(ta)==set(tb)
                talk=sorted(ta)
                for metric,n,d,ci_key in (
                    ("raw","raw","atoms" if proto=="fa" else "groups","raw_paired_95"),
                    ("Z","Z","atoms" if proto=="fa" else "groups","Z_paired_95"),
                    ("W","W","ref_chars_total","W_paired_95")):
                    close(qa[n]-qb[n],row[f"{proto}_xxl_d_{metric}"])
                    if bootstrap_only:
                        bootstrap([ta[k][n]*ta[k][d] for k in talk],[tb[k][n]*tb[k][d] for k in talk],
                                  [ta[k][d] for k in talk],[tb[k][d] for k in talk],row[f"{proto}_xxl_ci"][ci_key])
                        ci_count+=1
            if bootstrap_only:
                ta,tb=left["lat"]["per_talk"],right["lat"]["per_talk"]
                talk=sorted(ta)
                assert set(ta)==set(tb)
                bootstrap([ta[k]["laal_sum"] for k in talk],[tb[k]["laal_sum"] for k in talk],
                          [ta[k]["latency_n"] for k in talk],[tb[k]["latency_n"] for k in talk],row["vec_xxl_ci"]["laal_ms_paired_95"])
                ci_count+=1
    for split in ("acl60_dev","mustc_dev"):
        for m,v in read(f"three_arm_{split}.json").items():
            ts=list(v["per_talk"].values())
            den=sum(x["ref_chars"] for x in ts);shared=sum(x["shared_ref_chars"] for x in ts)
            close(v["coverage"]["ratio"], shared/den)
            for name,r in v["contrasts"].items():
                a,b=name.split("-")
                parts=[(x["arms"][a],x["arms"][b]) for x in ts]
                contrib=[sum(x["pairs"][name].values()) for x in ts]
                close(sum(contrib)/den,r["full_delta"])
                close(sum(q["shared_num"]-p["shared_num"] for q,p in parts)/shared,r["shared_delta"])
                close(sum(r["pairwise_coverage_contribution"].values()),r["full_delta"])
                for t,z in v["per_talk"].items():
                    close(sum(z["pairs"][name].values()),z["arms"][a]["w_num"]-z["arms"][b]["w_num"])
                if bootstrap_only:
                    for key,n,d in (("shared_ci","shared_num","shared_ref_chars"),("full_ci","w_num","ref_chars")):
                        take=[x[d] for x in ts]
                        bootstrap([q[n] for q,p in parts],[p[n] for q,p in parts],take,take,r[key]["ci"])
                        ci_count+=1
    clips=read("dev_clip_scores_numeric.json")
    clip_subsets=read("dev_clip_subsets.json")
    for name, groups in clip_subsets.items():
        a,b=name.split(" - ")
        x,y=clips[a],clips[b]
        assert len(x)==len(y)==40 and all(i==p["idx"]==q["idx"] and p["ref_chars"]==q["ref_chars"]
                                        for i,(p,q) in enumerate(zip(x,y,strict=True)))
        long=[i for i,v in enumerate(y) if v["ref_chars"]>40.5]
        nonempty=[i for i,v in enumerate(y) if not v["is_empty"]]
        for sub,ids in (("all_40",list(range(40))),("orig_nonempty",nonempty),("long20_all",long),
                        ("orig_nonempty_long",[i for i in nonempty if i in long])):
            rec=groups[sub]
            assert rec["n"]==len(ids)
            for metric,col in (("raw","xxl_raw"),("Z","xxl_Z"),("W","xxl_nb0")):
                weights=[x[i]["ref_chars"] if metric=="W" else 1 for i in ids]
                left=[x[i][col]*w for i,w in zip(ids,weights,strict=True)]
                right=[y[i][col]*w for i,w in zip(ids,weights,strict=True)]
                close((sum(left)-sum(right))/sum(weights),rec[f"d_xxl_{metric}"])
                if bootstrap_only:
                    bootstrap(left,right,weights,weights,rec[f"xxl_{metric}_paired_95"])
                    ci_count+=1
    verdict=read("dev_gate_verdict.json")
    for choice,r in verdict["gate_checks"].items():
        for test,x in r["checks"].items():
            assert x["passed"]==(x["actual"]>=x["threshold"] if x["direction"]=="min" else x["actual"]<=x["threshold"])
        assert r["numeric_passed"]==all(x["passed"] for x in r["checks"].values())
        assert r["passed"]==(r["numeric_passed"] and r["factual_veto"]=="pass")
    assert verdict["test_authorized"] == (verdict["selected_threshold"] is not None)
    if (ROOT/"SHA256SUMS").exists():
        for line in (ROOT/"SHA256SUMS").read_text().splitlines():
            digest,name=line.split(maxsplit=1)
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    if bootstrap_only:
        print("PASS NumPy 10,000-draw intervals",ci_count)
    else:
        print("PASS Python standard-library arithmetic and contribution identities",count)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--bootstrap",action="store_true")
    verify(p.parse_args().bootstrap)

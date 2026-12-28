"""Decode the compact reviewer form only after judgments have been recorded."""
from pathlib import Path
from collections import Counter
import json
import sys
from collect import read, save
from stage01.c2_semantics import paired,parse_judgment,stratify

root = Path(__file__).resolve().parent


def expand(form, marks):
    labels = marks.split()
    assert len(form["words"])==len(labels),(form["code"],len(form["words"]),marks)
    return [parse_judgment(k,form["commits"],w["observe"]-1) for w,k in zip(form["words"],labels,strict=True)]


def parse():
    forms = {r["code"]:r for r in read(root/"blind_forms.jsonl")}
    parsed = {}
    for line in (root/"ratings.txt").read_text().splitlines():
        if not line.strip():
            continue
        ids, _, marks = line.partition(" ")
        for code in ids.split(","):
            assert code not in parsed,code
            try:
                parsed[code] = expand(forms[code],marks)
            except Exception:
                print(code,marks,forms[code])
                raise
    print("REVIEWED",len(parsed),len(forms),"MISSING",list(k for k in forms if k not in parsed)[:9])
    return parsed,forms


def aggregate(data,rows,key,parsed):
    review = {}
    for entry in key:
        for arm in entry["arms"]:
            pair = (entry["id"],arm)
            assert pair not in review
            review[pair] = (entry["code"],parsed[entry["code"]])
    table = {(row["id"],row["arm"]):row for row in rows}
    assert set(table)==set(review)
    items = []
    for r in data:
        uid = r["id"]
        arms = [a for s,a in table if s==uid]
        for j,t in enumerate(r["targets"]):
            i = t["first"]
            cuts = {a:table[uid,a]["ledger"]["cuts"][i] for a in arms}
            assert all(c["index"]==t["word"] for c in cuts.values())
            c,f = (cuts[a]["coverage"]=="full" for a in ("c2","fixed"))
            req = t["required"]
            items.append(dict(id=uid,talk=r["talk"],group=r["group"],word=t["word"],edge=t["edge"],
                              observe=t["observe"],first=i,required_frames=req,word_samples=t["duration"],
                              required="1-8" if req<=8 else "9-35" if req<=35 else ">35",
                              duration="short" if t["duration"]<=6400 else "long",
                              quota="enough" if req<=cuts["fixed"]["received"] else "shortfall",
                              coverage="both" if c and f else "gain" if c else "loss" if f else "neither",
                              actual={a:cuts[a]["coverage"] for a in arms},
                              codes={a:review[uid,a][0] for a in arms},
                              judgments={a:review[uid,a][1][j] for a in arms}))
    return items


def arm_stats(items,arm):
    pairs = [(x,x["judgments"][arm]) for x in items if x["judgments"][arm]["known"]]
    safe = [r for x,r in pairs]
    return dict(n=len(safe),unknown=len(items)-len(safe),
                **{k:sum(r[k] for r in safe) for k in ("timely","late","final","conflict")},
                wrong=sum(r["wrong"] is not None for r in safe),
                missed=sum(r["wrong"] is None and (r["correct"] is None or r["lost"]) for r in safe),
                early=sum(r["correct"] is not None and r["correct"]<=x["first"] for x,r in pairs),
                early_wrong=sum(r["wrong"] is not None and r["wrong"]<=x["first"] for x,r in pairs),
                double=sum(r["double"] is not None for r in safe))


def analyze(items):
    result = {}
    for g in ("natural","hard"):
        rows = [x for x in items if x["group"]==g]
        stats = {"strata":stratify(rows)}
        for key in ("strict","all","near_onset","near_offset","both"):
            sub = [x for x in rows if key=="all" or x["edge"]==key]
            stats[key] = {k:paired(sub,outcome=k,bootstrap=True) for k in ("timely","final")}
            arms = rows[0]["judgments"]
            stats[key]["arms"] = {a:arm_stats(sub,a) for a in arms}
            stats[key]["common"] = {a:arm_stats([x for x in sub if all(y["known"] for y in x["judgments"].values())],a) for a in arms}
            if "fixed_mfa" in arms:
                stats[key]["mfa_pair"] = paired(sub,arm="mfa",control="fixed_mfa",bootstrap=True)
        result[g]=stats
    return result


if __name__=="__main__":
    parsed,forms = parse()
    if len(sys.argv)>1:
        assert set(parsed)==set(forms)
        panel = aggregate(read(root/"locked/manifest.jsonl"),read(root/"verified.jsonl"),read(root/"blind_key.jsonl"),parsed)
        summary = analyze(panel)
        save(root/"word_panel.jsonl",panel)
        with (root/"paired.json").open("x") as f:
            json.dump(summary,f,indent=2,ensure_ascii=False,allow_nan=False)
        for g,v in summary.items():
            print(g,{k:x for k,x in v["strict"]["timely"].items() if k!="by_talk"})

"""Verify complete trajectories, score physical coverage, and randomize review units."""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from stage01.c2_translation import audit_translation, fixed_schedule, source_targets


def read(path):
    return [json.loads(line) for line in path.open()]


def save(path, rows):
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row,allow_nan=False,ensure_ascii=False),file=f)


def verify(root):
    job = Path((root/"decode_claim/owner").read_text().strip())
    out = job/"npu_run"
    if "COMPLETE translate" not in (out/"run.log").read_text():
        raise ValueError("Incomplete decode")
    data = read(root/"locked/manifest.jsonl")
    plan = json.loads((out/"schedule.json").read_text())
    decoded = {}
    for key in ("first","last"):
        for path in sorted(out.glob(f"{key}*.jsonl")):
            for row in read(path):
                uid,arm = row["id"],row["arm"]
                if (uid,arm) in decoded:
                    raise ValueError("Duplicate arm")
                decoded[uid,arm] = row
    table = []
    scores = []
    for g in ("natural","hard"):
        records = [r for r in data if r["group"]==g]
        ids = [r["id"] for r in records]
        n = sum(len(r["cuts"]) for r in records)
        arms = ["zero","c2","mfa",*plan[g]]
        totals = {}
        for arm in arms:
            rows = []
            for rec in records:
                uid = rec["id"]
                assert rec["targets"]==source_targets(rec)
                row = decoded.pop((uid,arm))
                assert row["group"]==g and row["instance"]["index"]==uid
                turns = row["turns"]
                ledger = audit_translation(rec,turns,arm,plan[g].get(arm,{}).get(uid))
                assert ledger==row["ledger"]
                pred = "".join(t["accepted_text"] for t in turns).strip()
                assert pred == row["instance"]["prediction"]
                rows.append(row)
                scores.append(dict(id=f"{arm}:{uid}",src=rec["source_text"],mt=pred,ref=rec["target_text"]))
            totals[arm] = {r["id"]:r["ledger"]["total"] for r in rows}
            table.extend(rows)
            print(g,arm,n,sum(totals[arm].values()))
        assert plan[g]["fixed"]==fixed_schedule(records,totals["c2"])
        assert sum(totals["fixed"].values()) == sum(totals["c2"].values())
        diff = sum(totals["mfa"].values())-sum(totals["c2"].values())
        assert ("fixed_mfa" in arms)==(abs(diff)>n)
        if abs(diff)>n:
            assert plan[g]["fixed_mfa"]==fixed_schedule(records,totals["mfa"])
            assert sum(totals["fixed_mfa"].values())==sum(totals["mfa"].values())
        assert all(len({r["rank"] for r in table if r["id"]==uid})==1 for uid in ids)
    assert not decoded
    return data,table,scores


def blind(data,table,root,*,preview=False):
    rng = random.Random(20261215)
    key,forms,display = [],[],[]
    rng.shuffle(data)
    for n,rec in enumerate(data,1):
        histories = defaultdict(list)
        for row in table:
            if row["id"]==rec["id"]:
                histories[tuple(t["accepted_text"] for t in row["turns"])].append(row["arm"])
        if preview and not histories:
            continue
        distinct = sorted(histories)
        random.Random(f"20261215:{n}").shuffle(distinct)
        words = [dict(index=t["word"],label=rec["labels"][t["word"]],observe=t["observe"]+1)
                 for t in rec["targets"]]
        line = " ".join(f"{w['label']}@{w['observe']}" for w in words)
        display.append(f"{n} {rec['source_text']}\n{rec['target_text']}\n{line}")
        for j,history in enumerate(distinct):
            code = f"{n}{chr(97+j)}"
            display.append(code+" "+" ".join(f"{i+1}{s}" for i,s in enumerate(history) if s))
            forms.append(dict(code=code,src=rec["source_text"],ref=rec["target_text"],words=words,
                              commits=history,ratings=[],repeat=None,hallucination=None,notes=""))
            key.append(dict(code=code,id=rec["id"],arms=histories[history]))
    if preview:
        return forms,display
    save(root/"blind_key.jsonl",key)
    save(root/"blind_forms.jsonl",forms)
    with (root/"blind.txt").open("x") as f:
        print("\n".join(display),file=f)
    print("TRAJECTORIES",len(key),len(table))


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    data,table,scores = verify(root)
    save(root/"xl_input.jsonl",scores)
    save(root/"verified.jsonl",table)
    blind(data,table,root)

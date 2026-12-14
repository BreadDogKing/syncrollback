"""Recover actual training visits through the frozen checkpoint from rank ledgers."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json

root = Path(__file__).resolve().parent
sft = root.parent / "en_zh_960ms_sft_short_window_20261213_r1"
train = sft/"npu_run/train"
cfg = json.loads((train/"step_500/checkpoint.json").read_text())
assert sha256((sft/"train.jsonl").read_bytes()).hexdigest() == cfg["train_manifest_sha256"]
visits = Counter()
for rank in range(8):
    for line in (train/f"rank_{rank}.jsonl").open():
        row = json.loads(line)
        if row["step"] <= cfg["optimizer_step"]:
            visits[row["id"]] += 1
assert len(visits)==8000 and set(visits.values())=={2}
dist = Counter()
for line in (sft/"train.jsonl").open():
    rec = json.loads(line)
    assert visits[rec["id"]]==2
    last = 0
    for i,t in enumerate(rec["turns"]):
        n = t["end_sample"]-last
        assert 0 < n <= 15360
        kind = "nonfinal" if i+1<len(rec["turns"]) else "natural_end" if rec["natural_end"] else "window_end"
        if kind=="nonfinal":
            assert n==15360
        f = max(1,round(n/320))
        dist[kind, f, bool(i), bool(t["target_text"])] += visits[rec["id"]]
        last += n
with (root/"lengths.json").open("x") as handle:
    json.dump([dict(kind=k,frames=f,history=h,text=y,n=n) for (k,f,h,y),n in sorted(dist.items())],handle)
for kind in ("nonfinal","natural_end","window_end"):
    print(kind, sum(n for (k,f,h,y),n in dist.items() if k==kind),
          sum(n for (k,f,h,y),n in dist.items() if k==kind and h),
          sum(n for (k,f,h,y),n in dist.items() if k==kind and f==48),max([f for k,f,h,y in dist if k==kind],default=0))

"""Nearest-budget onset operating point, selected by frame count only."""
import json
from pathlib import Path

import torch
from acoustic import read
from stage01.causal_replay import decision, paired_estimates
from stage01.run_stage1_streaming import load_probe_checkpoint

root = Path(__file__).resolve().parent
old = root.parent/"en_zh_960ms_3track_20261214_r1"
dev = root/"development"
budget = root/"budget_only"
options = json.loads((budget/"curve.json").read_text())
point = min(options,key=lambda k:abs(options[k]["strict"]["total"]-16121))
threshold = float(point.split("_")[1])
probe = load_probe_checkpoint(old/"train_r1/npu_run/C2.pt",torch.device("cpu"))
c2 = read(dev/"probe_0.5.jsonl")
alt = read(budget/f"{point}.jsonl")
fixed = read(dev/"fixed_8.jsonl")
stats, _ = paired_estimates(c2,alt,20261215)
stress = json.loads((dev/"stress.json").read_text())
by_id = {}
for x in stress:
    by_id.setdefault(x["id"],[]).append(x)
for uid, tests in by_id.items():
    windows = torch.load(old/f"dev_r1/npu_run/{uid}.pt",map_location="cpu",weights_only=True)
    for x in tests:
        v = decision(probe,windows[x["cut"],0],"onset",trigger=threshold,diagnostics=True)
        assert (v["activity"]>=.5)==x["vad"]
        x["matched"] = v["vad"]
summary = {k:sum(x["matched"] for x in stress if x["kind"]==k) for k in ("before","after","end","silent")}
result = dict(trigger=threshold,delta_frames=sum(x["received"] for x in alt)-sum(x["received"] for x in c2),
              cluster=stats,stress_held=summary)
with (budget/"comparison.json").open("x") as f:
    json.dump(result,f,indent=2)
print(result)

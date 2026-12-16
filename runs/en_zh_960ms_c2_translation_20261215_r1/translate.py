"""One worker per NPU. Freeze the global fixed schedules before distributing fixed work."""
import json
from pathlib import Path
import sys
import time
sys.modules.setdefault("bitsandbytes",None)
import torch
from acoustic import read, pcm
from bench import load_model
from stage01.c2_translation import audit_translation, fixed_schedule, source_targets
from stage01.run_stage1_streaming import stream_single_utterance, load_probe_checkpoint

OPTIONS = dict(tgt_lang="zh", chunk_ms=960, max_new_tokens=48, enable_external_tail_truncation=False,
               max_kv_len=None, max_retain_frames=35)


class CPUDetector:
    """Match the frozen dev probe numerics. Transfer and compute are inside the turn timer."""
    def __init__(self,path):
        self.model = load_probe_checkpoint(path,torch.device("cpu"))

    def predict_probs(self, raw):
        return self.model.predict_probs(raw.detach().cpu())


def allocate(data, workers):
    loads = [0]*workers
    mapping = {}
    for rec in sorted(data,key=lambda r:-r["samples"]):
        k = loads.index(min(loads))
        loads[k] += 1+len(rec["cuts"])
        mapping[rec["id"]] = k
    return mapping


def write(path, obj):
    with path.open("x") as handle:
        json.dump(obj,handle,ensure_ascii=False,allow_nan=False)


def wait(out, markers):
    until = time.monotonic()+3600
    while not all((out/m).exists() for m in markers):
        if list(out.glob("failed*")) or time.monotonic()>until:
            raise RuntimeError("Worker failed or timed out")
        time.sleep(1)


def schedule(data,out,world):
    wait(out,[f"ready{k}" for k in range(world)])
    receipts = [r for k in range(world) for r in read(out/f"first{k}.jsonl")]
    result = {}
    for group in sorted({r["group"] for r in data}):
        records = [r for r in data if r["group"]==group]
        counts = {}
        for arm in ("c2","mfa"):
            rows = {r["id"]:r for r in receipts if r["arm"]==arm and r["group"]==group}
            if len(rows)!=len(records):
                raise ValueError("Missing arm")
            counts[arm] = {r["id"]:audit_translation(r,rows[r["id"]]["turns"],arm)["total"] for r in records}
        n = sum(len(r["cuts"]) for r in records)
        result[group] = {"fixed":fixed_schedule(records,counts["c2"])}
        gap = sum(counts["mfa"].values())-sum(counts["c2"].values())
        if abs(gap)>n:
            result[group]["fixed_mfa"] = fixed_schedule(records,counts["mfa"])
        print("SCHEDULE",group,n,gap,list(result[group]))
    write(out/"schedule.json",result)
    (out/"scheduled").touch(exist_ok=False)


def run_worker(root,out,rank,world):
    data = read(root/"locked/manifest.jsonl")
    assert all(source_targets(r)==r["targets"] for r in data)
    mapping = allocate(data,world)
    work = [r for r in data if mapping[r["id"]]==rank]
    model = load_model(rank)
    detector = CPUDetector(root.parent/"en_zh_960ms_3track_20261214_r1/train_r1/npu_run/C2.pt")
    stream_single_utterance(model,pcm(work[0])[:24000],utt_id="warm",policy="probe_only",probe=detector,**OPTIONS)

    def decode(rec, arm, f, quotas=None):
        policy = dict(mfa="mfa_word_holdback",zero="no_retain",c2="probe_only").get(arm,"fixed_holdback")
        inst,turns = stream_single_utterance(
            model,pcm(rec),utt_id=rec["id"],policy=policy,probe=detector if arm=="c2" else None,
            word_intervals=rec["word_intervals"] if arm=="mfa" else None, fixed_quotas=quotas,**OPTIONS)
        ledger = audit_translation(rec,turns,arm,quotas)
        row = dict(id=rec["id"],arm=arm,group=rec["group"],rank=rank,turns=turns,instance=inst,ledger=ledger)
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
        print("DECODED",arm,rec["group"],len(turns),ledger["total"])

    with (out/f"first{rank}.jsonl").open("x",buffering=1) as f:
        for i,rec in enumerate(work):
            for arm in (("c2","mfa") if (rank+i)%2 else ("mfa","c2")):
                decode(rec,arm,f)
    (out/f"ready{rank}").touch(exist_ok=False)
    if rank==0:
        schedule(data,out,world)
    wait(out,["scheduled"])
    plan = json.loads((out/"schedule.json").read_text())
    fixed_work = [r for r in data if mapping[r["id"]]==rank]
    with (out/f"last{rank}.jsonl").open("x",buffering=1) as f:
        for i, rec in enumerate(fixed_work):
            arms = plan[rec["group"]]
            for arm in (["zero",*arms] if (rank+i)%2 else [*arms,"zero"]):
                decode(rec,arm,f,None if arm=="zero" else arms[arm][rec["id"]])


if __name__=="__main__":
    root,out = map(Path,sys.argv[1:3])
    rank,world = map(int,sys.argv[3:])
    try:
        run_worker(root,out,rank,world)
    except BaseException:
        (out/f"failed{rank}").touch()
        raise

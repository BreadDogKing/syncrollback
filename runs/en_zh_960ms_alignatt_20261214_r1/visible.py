from pathlib import Path
import json

d = Path(__file__).resolve().parent
out = d / "collect_r1/npu_run"


def read(n):
    return [json.loads(l) for l in (d / (n + ".jsonl")).read_text().splitlines()]


def turns(i):
    return json.loads((out / f"turns{i}.json").read_text())


def talk(x):
    return Path(x["wav_path"]).stem


panel = read("panel")

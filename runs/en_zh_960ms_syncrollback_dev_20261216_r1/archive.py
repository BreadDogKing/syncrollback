"""Read private archive inputs without importing the original executing scripts."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "en_zh_960ms_alignatt_20261214_r1"
MIX = HERE.parent / "en_zh_alignatt4llm_20261215_r10"
C2 = HERE.parent / "en_zh_960ms_c2_translation_20261215_r1"
OBS = OLD / "collect_r1/npu_run"
MOVE = OLD / "move_r1/npu_run"


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def dump(name, data):
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path = HERE / name
    if path.exists():
        if path.read_text() != body:
            raise ValueError(f"Frozen output differs: {name}")
    else:
        with path.open("x") as out:
            out.write(body)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_archive():
    assert digest(HERE / "ARCHIVE_PROTOCOL.md") == (HERE / "protocol.sha256").read_text().split()[0]
    panel = rows(OLD / "panel.jsonl")
    turns, audio = {}, {}
    for i, row in enumerate(panel):
        if i == 9:
            continue
        accepted, columns, samples = [], [], []
        seq = json.loads((OBS / f"turns{i}.json").read_text())
        for j, t in enumerate(seq):
            sl = t["sl"]
            start, end = t["audio_span"]
            assert sl["start"] == j * 15360 == sl["encoder_start_sample"] + sl["raw_start_frame"] * 320
            assert sl["cut"] == min(row["samples"], (j+1)*15360)
            assert sl["received"] == 0 and end - start == sl["frames"] == len(t["vad"])
            assert t["final"] == (j == len(seq)-1) and t["turn"] == j
            assert not columns or columns[-1] < start
            columns.extend(range(start, end))
            samples.extend(range(sl["start"], sl["start"] + sl["frames"]*320, 320))
            accepted.extend(t["ids"])
            assert samples == t["samples"] and columns == t["columns"] and accepted == t["accepted"]
            assert samples[-1] < sl["cut"] and samples == list(range(0, len(samples)*320, 320))
            assert t["stats"]["positions"] == list(range(t["text_span"][0]-1, t["text_span"][0]+len(t["ids"])))
            a = np.load(OBS / f"att{i}_{j}.npy", mmap_mode="r", allow_pickle=False)
            assert a.shape == (1152, len(t["ids"])+1, len(samples))
            assert np.isfinite(a).all() and a.min() >= 0 and a.sum(-1).max() <= 1.0001
            audio[i, j] = a[:, 1:]
            turns[i, j] = t
    assert len(turns) == 159 and sum(not t["final"] for t in turns.values()) == 120
    return panel, turns, audio

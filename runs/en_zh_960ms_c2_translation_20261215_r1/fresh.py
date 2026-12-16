import sys
from pathlib import Path
import torch
from acoustic import encoder, pcm, read
from stage01.causal_boundaries import CHUNK, FRAME

run, out = map(Path,sys.argv[1:3])
old = run.parent/"en_zh_960ms_3track_20261214_r1"
encode = encoder(0)
result = {}
for rec in read(old/"input/dev.jsonl"):
    end = rec["samples"]
    n = end % CHUNK
    if 0 < n <= FRAME//2 and end > CHUNK:
        state = encode(pcm(rec), n)[0]
        assert state.shape == (1,1280)
        result[rec["id"]] = state.clone()
assert len(result) == 2
with (out/"fresh.pt").open("xb") as f:
    torch.save(result, f)
print("SUPPLEMENTED",len(result))

"""Precompute raw suffixes keyed by the actual encoder window, never by label."""
from collections import defaultdict
from pathlib import Path
import sys
import torch
from acoustic import encoder, pcm, read
from stage01.causal_boundaries import CHUNK, CAP, FRAME

def keys(cursor,end):
    # The encoder sees exactly the same waveform when the 15 s left window
    # reaches onset. In that case one maximal raw suffix contains all shorter ones.
    groups = {}
    for old in range(min(CAP,cursor//FRAME)+1):
        start=cursor-old*FRAME
        origin=max(0,start-240000)
        groups[origin]=start
    return groups

def prepare(run,out,rank,world):
    data=read(run/'input/dev.jsonl')
    encode=encoder(rank)
    stress=defaultdict(list)
    for row in read(run/'stress.jsonl'):
        stress[row['id']].append(row['cut'])
    # Distribute long utterances round-robin.
    ordered=sorted(data,key=lambda x:-x['samples'])
    count=0
    for idx in range(rank,len(ordered),world):
        rec=ordered[idx]
        audio=pcm(rec)
        windows={}
        for cursor in range(0,len(audio),CHUNK):
            end=min(cursor+CHUNK,len(audio))
            for origin,start in keys(cursor,end).items():
                # At a partial final frame, round left and right on a common grid.
                raw=encode(audio[:end],end-start)[0]
                windows[end,origin]=raw.clone()
            if cursor and end-cursor<=FRAME//2:
                windows[end,max(0,cursor-240000),"fresh"]=encode(audio[:end],end-cursor)[0].clone()
        for cut in stress[rec['id']]:
            windows[cut,0]=encode(audio[:cut],min(cut,CHUNK))[0].clone()
        with (out/f"{rec['id']}.pt").open('xb') as f:
            torch.save(windows,f)
        count+=len(windows)
        print('DEV_WINDOWS',rank,idx,count,flush=True)

if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))

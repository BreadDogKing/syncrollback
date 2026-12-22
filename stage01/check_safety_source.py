"""Recompute the private A window inventory from PCM without any model or alignment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import wave

MANIFEST = "8fb44c0566b08910f97089d2042ce1f293798144f6d160502eb6372c5b41267f"
SOURCE = "0867a7809e68ba4df3febd1a774acc1696d180cb3721ec53fcc05acae5606540"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(manifest: Path, source: Path):
    data = manifest.read_bytes()
    receipt = source.read_bytes()
    if digest(data) != MANIFEST or digest(receipt) != SOURCE:
        raise ValueError("Unexpected safety inventory")
    records = list(map(json.loads, data.splitlines()))
    locked = json.loads(receipt)
    if locked["manifest"] != MANIFEST or len(records) != 21 or len(set(r["talk"] for r in records)) != 21:
        raise ValueError("Panel mismatch")
    lengths = []
    for i, (row, item) in enumerate(zip(records, locked["cases"], strict=True), 1):
        path = Path(row["wav_path"])
        start = round(row["offset_sec"] * 16000)
        n = round(row["duration_sec"] * 16000)
        end = start + n
        with wave.open(str(path)) as audio:
            if audio.getparams()[:3] != (1, 2, 16000) or end > audio.getnframes():
                raise ValueError("Unexpected PCM or EOF")
            left, right = max(0, start-32000), min(audio.getnframes(), end+32000)
            audio.setpos(left)
            context = audio.readframes(right-left)
            audio.setpos(start)
            pcm = audio.readframes(n)
        chunks = [digest(pcm[j:j+30720]) for j in range(0, len(pcm), 30720)]
        if not (item["case"] == f"A{i:02}" and row["talk"] == path.stem
                and item["window"] == [start, end] and item["adjacent"] == [left, right]
                and item["context_sha"] == digest(context) and len(context) == 2*(right-left)
                and pcm == context[2*(start-left):2*(end-left)] and len(pcm) == n*2
                and item["pcm"] == row["pcm_sha256"] == digest(pcm) and item["chunk_sha"] == chunks
                and item["samples"] == row["samples"] == n and item["last"] == len(chunks)-1
                and item["tail"] == n-15360*item["last"] and 1 <= item["tail"] <= 15360
                and item["natural_end"] is row["natural_end"] is True and item["target"].strip()
                and all(item[k].lower() in row["source_text"].lower() for k in ("trigger", "cue"))):
            raise ValueError(f"Source mismatch at index {i}")
        lengths.append(n)
    return dict(manifest=MANIFEST, source=SOURCE, windows=len(lengths), samples=sum(lengths),
                turns=sum((n+15359)//15360 for n in lengths), propositions=len(locked["cases"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.source), sort_keys=True))

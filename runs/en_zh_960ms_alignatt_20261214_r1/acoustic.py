"""Read fixed waveform segments and run the deployed raw-state encoder."""

import hashlib
import json
import wave
import numpy as np


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def pcm(record):
    with wave.open(record["wav_path"]) as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError("PCM format drift")
        f.setpos(round(record["offset_sec"] * 16000))
        raw = f.readframes(record["samples"])
    if len(raw) != record["samples"] * 2 or hashlib.sha256(raw).hexdigest() != record["pcm_sha256"]:
        raise ValueError("PCM drift")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768

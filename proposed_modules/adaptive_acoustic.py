"""Inference only for the frozen C2 + adaptive onset models, 20 ms per frame."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

C2_SHA256 = "d4fd81beea661129d51a3a4f0eedc8a763e4adcf3fd4ce4a132b7395bd4a155b"
TREE_SHA256 = {
    "hist.joblib": "e3b56582ff06342c4acb9e483a05224b5847a8bde77cf3f867cb7fbdeddf3299",
    "position.joblib": "3824e94acf727f33c6cc37c8ab747286ba9874ae4adab068574e51e66b079650",
}
# Same fitted trees exported without the training-only NumPy 2 generator.
INFERENCE_SHA256 = {
    "hist.joblib": "689cdf138f15593cd7d1682b16d55f6c6684e841bbb81850e38738e6db9f271b",
    "position.joblib": "bb80095b1c8d0554eafb5e75371b8e7a594fcdbd57c7025f4b44b5cae67069f4",
}
PRESETS = {
    "balanced": dict(weight=.50, threshold=.50, penalty=80),
    "low_fp": dict(weight=.80, threshold=.57, penalty=80),
    "lower_error": dict(weight=.50, threshold=.50, penalty=40),
    "coverage": dict(weight=.50, threshold=.50, penalty=120),
}


def tail_probabilities(channels: tuple[torch.Tensor, ...], lengths: list[int]) -> np.ndarray:
    """Select valid, unpadded suffixes after running C2 on the masked full slices."""
    if len(channels) != 3 or not lengths or any(x.ndim != 2 or x.shape != channels[0].shape for x in channels):
        raise ValueError("Expected three [B,S] probability tensors")
    batch, width = channels[0].shape
    if batch != len(lengths) or any(type(n) is not int or not 48 <= n <= min(width, 83) for n in lengths):
        raise ValueError("Expected 48 new frames and 0 to 35 carried frames per non-final slice")
    tails = torch.stack([torch.stack([x[i, n-40:n] for x in channels]) for i, n in enumerate(lengths)])
    return np.asarray(tails.detach().float().cpu().tolist(), dtype=np.float32)


def position_features(p: np.ndarray) -> np.ndarray:
    # Feature order is part of the frozen position model.
    onset, unfinished, activity = p[:, :, ::-1].transpose(1, 0, 2)
    channels = (onset, unfinished, activity)
    n = len(p)
    i = np.arange(35)
    columns = [np.broadcast_to(i, (n, 35))]
    for z in channels:
        for offset in range(-3, 4):
            columns.append(z[:, np.maximum(i + offset, 0)])
        for j in (0, 1, 3):
            columns.append(np.broadcast_to(z[:, j:j+1], (n, 35)))
        columns.append(np.cumsum(z[:, :35], axis=1) / (i + 1))
    left = np.c_[np.zeros(n), onset[:, :34]]
    peaks = (onset[:, :35] >= left) & (onset[:, :35] >= onset[:, 1:36]) & (onset[:, :35] >= .35)
    for step in (0, 2, 4):
        index = np.maximum(0, i - step)
        for z, fn in zip(channels, (np.maximum, np.minimum, np.minimum)):
            columns.append(fn.accumulate(z[:, :35], axis=1)[:, index])
        columns.append(peaks.cumsum(1)[:, index])
    columns.extend([onset[:, :35] - left, onset[:, :35] - onset[:, 1:36],
                    unfinished[:, :35] - unfinished[:, 1:36]])
    return np.stack(columns, axis=2).astype(np.float32).reshape(n * 35, -1)


def cdf(model, p: np.ndarray) -> np.ndarray:
    scores = model.predict_proba(position_features(p))[:, 1].reshape(len(p), 35)
    mass = scores.sum(1, keepdims=True)
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("Invalid onset mass")
    return scores.cumsum(1) / mass


def gate_features(p: np.ndarray) -> np.ndarray:
    a, b, c = p[:, :, ::-1].transpose(1, 0, 2)
    return np.c_[a[:, :8], b[:, :8], c[:, :8],
                 np.log((b[:, 0] + 1e-6) / (1 - b[:, 0] + 1e-6)),
                 a[:, :5].max(1), b[:, 0] - b[:, 1], c[:, 0] - c[:, 1],
                 b[:, :6].min(1)]


def choose_frames(post: np.ndarray, penalty: float) -> np.ndarray:
    """Minimize expected absolute error plus the cost of missing the onset."""
    if penalty < 0 or not np.isfinite(penalty):
        raise ValueError('Invalid late penalty')
    distances = np.arange(1, 36)
    mass = np.diff(post, axis=1, prepend=0.)
    cost = mass @ np.abs(distances[:, None] - distances)
    return 1 + (cost + penalty * (1 - post)).argmin(1)


class AcousticDetector:
    def __init__(self, folder: Path, mode: str = "balanced"):
        if mode not in PRESETS:
            raise ValueError("Unknown acoustic preset")
        self.mode = mode
        payloads = {name: (folder / name).read_bytes() for name in TREE_SHA256}
        self.digests = {name: sha256(raw).hexdigest() for name, raw in payloads.items()}
        if self.digests not in (TREE_SHA256, INFERENCE_SHA256):
            raise ValueError("Acoustic weight drift")
        from joblib import load

        self.gate = load(BytesIO(payloads["hist.joblib"]))
        self.position = load(BytesIO(payloads["position.joblib"]))

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float32)
        if p.ndim != 3 or p.shape[1:] != (3, 40) or not len(p):
            raise ValueError("Expected [B,3,40] C2 probabilities")
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("Invalid C2 probability")
        params = PRESETS[self.mode]
        weight = params["weight"]
        gate = self.gate.predict_proba(gate_features(p))[:, 1]
        if not np.isfinite(gate).all():
            raise ValueError("Invalid acoustic gate score")
        active = weight * gate + (1 - weight) * p[:, 1, -1] >= params["threshold"]
        result = np.zeros(len(p), dtype=np.int64)
        if active.any():
            result[active] = choose_frames(cdf(self.position, p[active]), params["penalty"])
        return result

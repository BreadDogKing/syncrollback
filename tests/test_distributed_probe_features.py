import argparse

import pytest
import torch

from stage01 import train_probe


def test_distributed_feature_mmap_uses_string_paths(tmp_path, monkeypatch):
    records = ['{"wav_path":"zero.wav"}\n', '{"wav_path":"one.wav"}\n']
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(records))
    shard_root = tmp_path / "features"
    shard_root.mkdir()
    rank_zero = [(torch.tensor([[0.0]]), [(0.0, 0.1)])]
    rank_one = [(torch.tensor([[1.0]]), [(0.1, 0.2)])]
    torch.save(rank_one, shard_root / "rank01.pt")

    def extract_features(shard_manifest, whisper_path, device):
        assert shard_manifest.read_text() == records[0]
        return rank_zero

    torch_load = torch.load

    def load_like_ascend(filename, *, map_location, mmap, weights_only):
        if mmap and not isinstance(filename, str):
            raise TypeError("f must be a string filename in order to use mmap argument")
        assert map_location == "cpu" and mmap and weights_only
        return torch_load(filename, map_location=map_location, mmap=mmap, weights_only=weights_only)

    monkeypatch.setattr(train_probe.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(train_probe.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(train_probe.dist, "barrier", lambda: None)
    monkeypatch.setattr(train_probe, "extract_whisper_features_for_manifest", extract_features)
    monkeypatch.setattr(train_probe.torch, "load", load_like_ascend)
    args = argparse.Namespace(
        manifest_jsonl=str(manifest), distributed_shards=str(shard_root),
        whisper_path="unused", max_samples=0,
    )

    items = train_probe.extract_distributed_features(args, torch.device("cpu"))

    assert [features.item() for features, _ in items] == [0.0, 1.0]
    spans = [span for _, item_spans in items for span in item_spans]
    assert spans == [(0.0, 0.1), (0.1, 0.2)]

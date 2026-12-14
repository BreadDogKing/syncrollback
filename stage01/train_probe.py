"""Stage 0a: Train the 0.65M 3-Channel `WordCompletenessProbe` on Frozen Whisper-large-v3 States.

Reads a JSONL manifest of word-aligned English audio utterances:
    {"wav_path": "/abs/or/rel/audio.wav", "words": [{"word": "neural", "start": 0.10, "end": 0.42}, ...]}
    (also supports optional "offset_sec" and "duration_sec" for slicing long-form talks!)

Training protocol:
  1. Extracts frozen `Whisper-large-v3` encoder hidden states (`50 Hz = 20 ms/frame`) once and
     caches them in memory (or `--cache-dir`) for fast multi-epoch training (~15 min on 1x 910B).
  2. During training, applies **random right-truncation augmentation** (slicing utterances at
     arbitrary frames, including mid-word cuts) so the probe accurately classifies `in_unfinished_word`
     at the right edge `S - 1` of live streaming chunks!
  3. Validates both frame-level F1 across all 3 channels AND **40ms New-Word Cut Detection Accuracy**
     (the exact Reviewer Counterexample #2 failure mode).
  4. Saves `checkpoints/probe.pt` ready for Stage 1 streaming inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

# Ensure repo root is importable when invoked as `python stage01/train_probe.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proposed_modules.device_compat import (  # noqa: E402
    autocast_context,
    preferred_dtype,
    resolve_device,
    set_local_device,
)
from proposed_modules.word_completeness_probe import (  # noqa: E402
    WordCompletenessProbe,
    build_probe_supervision_labels,
    extract_tail_boundary_candidates,
)

logger = logging.getLogger(__name__)


def load_wav_segment(
    wav_path: str | Path,
    *,
    target_sr: int = 16000,
    offset_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> np.ndarray:
    """Load mono float32 audio at `target_sr`, with optional slicing."""
    info = sf.info(str(wav_path))
    sr = int(info.samplerate)
    start_frame = max(0, int(round(offset_sec * sr)))
    frames = -1 if duration_sec is None else max(1, int(round(duration_sec * sr)))
    wav, _ = sf.read(str(wav_path), start=start_frame, frames=frames, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != target_sr and len(wav) > 0:
        # Lightweight linear resampling fallback (avoids hard librosa/torchaudio version locks)
        new_len = max(1, int(round(len(wav) * (target_sr / float(sr)))))
        old_idx = np.linspace(0.0, len(wav) - 1, num=len(wav), dtype=np.float64)
        new_idx = np.linspace(0.0, len(wav) - 1, num=new_len, dtype=np.float64)
        wav = np.interp(new_idx, old_idx, wav).astype(np.float32)
    return wav


def parse_word_spans(record: Dict[str, Any]) -> List[Tuple[float, float]]:
    """Parse word spans `(start_sec, end_sec)` from standard WhisperX / MFA / custom JSONL formats."""
    raw_words = record.get("words") or record.get("word_spans") or []
    spans: List[Tuple[float, float]] = []
    for item in raw_words:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            s, e = float(item[0]), float(item[1])
        elif isinstance(item, dict):
            s = float(item.get("start", item.get("start_sec", 0.0)))
            e = float(item.get("end", item.get("end_sec", s)))
        else:
            continue
        if e > s:
            spans.append((s, e))
    return spans


class WhisperFeatureProbeDataset(Dataset):
    """In-memory dataset of `(whisper_states [T, D], word_spans)` with random streaming-cut augmentation."""

    def __init__(
        self,
        items: Sequence[Tuple[torch.Tensor, List[Tuple[float, float]]]],
        *,
        random_right_cut: bool = True,
        min_frames: int = 25,
        max_frames: int = 1500,
    ) -> None:
        self.items = list(items)
        self.random_right_cut = random_right_cut
        self.min_frames = min_frames
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        feats, spans = self.items[idx]
        T = int(feats.shape[0])
        if self.random_right_cut and T > self.min_frames and random.random() < 0.7:
            # Randomly slice at a streaming boundary (50% right inside a word!)
            if spans and random.random() < 0.5:
                s_sec, e_sec = random.choice(spans)
                s_f = int(round(s_sec * 50.0))
                e_f = int(round(e_sec * 50.0))
                lo = max(self.min_frames, s_f + 1)
                hi = min(T, e_f - 1)
                if hi >= lo:
                    cut_f = random.randint(lo, hi)
                else:
                    cut_f = random.randint(self.min_frames, T)
            else:
                cut_f = random.randint(self.min_frames, T)
            feats = feats[:cut_f]
            T = cut_f

        T = min(T, self.max_frames)
        feats = feats[:T]
        b_tgt, u_tgt, a_tgt = build_probe_supervision_labels(spans, num_frames=T)
        return {
            "feats": feats,
            "b_tgt": b_tgt,
            "u_tgt": u_tgt,
            "a_tgt": a_tgt,
            "spans": spans,
        }


def collate_probe_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    max_t = max(int(item["feats"].shape[0]) for item in batch)
    dim = int(batch[0]["feats"].shape[-1])
    bsz = len(batch)

    feats = torch.zeros((bsz, max_t, dim), dtype=torch.float32)
    b_tgt = torch.zeros((bsz, max_t), dtype=torch.float32)
    u_tgt = torch.zeros((bsz, max_t), dtype=torch.float32)
    a_tgt = torch.zeros((bsz, max_t), dtype=torch.float32)
    mask = torch.zeros((bsz, max_t), dtype=torch.float32)

    for i, item in enumerate(batch):
        t = int(item["feats"].shape[0])
        feats[i, :t] = item["feats"].float()
        b_tgt[i, :t] = item["b_tgt"]
        u_tgt[i, :t] = item["u_tgt"]
        a_tgt[i, :t] = item["a_tgt"]
        mask[i, :t] = 1.0

    return {
        "feats": feats,
        "b_tgt": b_tgt,
        "u_tgt": u_tgt,
        "a_tgt": a_tgt,
        "mask": mask,
        "spans": [item["spans"] for item in batch],
    }


@torch.inference_mode()
def extract_whisper_features_for_manifest(
    manifest_jsonl: Path,
    whisper_path: str,
    device: torch.device,
    *,
    max_samples: int = 0,
    cache_pt: Optional[Path] = None,
) -> List[Tuple[torch.Tensor, List[Tuple[float, float]]]]:
    """Extract frozen Whisper encoder hidden states (`50 Hz`) for all manifest entries."""
    if cache_pt is not None and cache_pt.is_file():
        logger.info("Loading cached Whisper probe features from %s", cache_pt)
        return torch.load(cache_pt, map_location="cpu", weights_only=False)

    from transformers import WhisperFeatureExtractor, WhisperModel

    dt = preferred_dtype(device)
    logger.info("Loading Whisper encoder from %s (device=%s, dtype=%s)", whisper_path, device, dt)
    fe = WhisperFeatureExtractor.from_pretrained(whisper_path)
    whisper = WhisperModel.from_pretrained(whisper_path, torch_dtype=dt)
    encoder = whisper.get_encoder().to(device=device, dtype=dt).eval()
    del whisper

    items: List[Tuple[torch.Tensor, List[Tuple[float, float]]]] = []
    lines = [ln.strip() for ln in manifest_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_samples > 0:
        lines = lines[:max_samples]

    for idx, ln in enumerate(lines):
        rec = json.loads(ln)
        wav_path = rec["wav_path"]
        spans = parse_word_spans(rec)
        if not spans:
            continue
        wav = load_wav_segment(
            wav_path,
            offset_sec=float(rec.get("offset_sec", 0.0)),
            duration_sec=rec.get("duration_sec"),
        )
        if len(wav) < 320 * 5:
            continue
        # Whisper encoder window max 30s
        wav = wav[: 16000 * 30]
        num_frames = max(1, min(1500, int(round(len(wav) / 320.0))))
        feats = fe(wav, sampling_rate=16000, return_tensors="pt").input_features.to(
            device=device, dtype=dt
        )
        with autocast_context(device, dt):
            hidden = encoder(input_features=feats).last_hidden_state[0, :num_frames].cpu().to(torch.float16)
        items.append((hidden, spans))
        if (idx + 1) % 200 == 0:
            logger.info("Extracted Whisper features: %d / %d", idx + 1, len(lines))

    if cache_pt is not None:
        cache_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(items, cache_pt)
        logger.info("Saved cached Whisper features -> %s (%d utterances)", cache_pt, len(items))
    return items


def extract_distributed_features(args: argparse.Namespace, device: torch.device):
    rank, world_size = dist.get_rank(), dist.get_world_size()
    shard_root = Path(args.distributed_shards)
    shard_root.mkdir(parents=True, exist_ok=True)
    with Path(args.manifest_jsonl).open() as manifest:
        records = [line for line in manifest if line.strip()]
    if args.max_samples:
        records = records[:args.max_samples]
    shard_manifest = shard_root / f"rank{rank:02d}.jsonl"
    shard_manifest.write_text("".join(records[rank::world_size]))
    features = extract_whisper_features_for_manifest(shard_manifest, args.whisper_path, device)
    expected = len(records[rank::world_size])
    if len(features) != expected:
        raise RuntimeError(f"Rank {rank}: extracted {len(features)}/{expected} manifest rows")
    torch.save(features, shard_root / f"rank{rank:02d}.pt")
    logger.info("PROBE_FEATURES rank=%d samples=%d", rank, len(features))
    dist.barrier()
    shards = [
        torch.load(str(shard_root / f"rank{idx:02d}.pt"), map_location="cpu", mmap=True, weights_only=True)
        for idx in range(world_size)
    ]
    return [shards[idx % world_size][idx // world_size] for idx in range(len(records))]


@torch.no_grad()
def evaluate_probe(
    probe: WordCompletenessProbe,
    val_items: Sequence[Tuple[torch.Tensor, List[Tuple[float, float]]]],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate 3-channel frame F1 + 40ms new-word cut detection accuracy."""
    probe.eval()
    tp = [0, 0, 0]
    fp = [0, 0, 0]
    fn = [0, 0, 0]
    cut40_hits = 0
    cut40_total = 0

    for feats_fp16, spans in val_items:
        T = int(feats_fp16.shape[0])
        x = feats_fp16.unsqueeze(0).to(device=device, dtype=torch.float32)
        p_b, p_u, p_a = probe.predict_probs(x)
        t_b, t_u, t_a = build_probe_supervision_labels(spans, num_frames=T)
        preds = [(p_b[0].cpu() >= 0.5), (p_u[0].cpu() >= 0.5), (p_a[0].cpu() >= 0.5)]
        tgts = [(t_b >= 0.5), (t_u >= 0.5), (t_a >= 0.5)]
        for c in range(3):
            tp[c] += int((preds[c] & tgts[c]).sum().item())
            fp[c] += int((preds[c] & ~tgts[c]).sum().item())
            fn[c] += int((~preds[c] & tgts[c]).sum().item())

        # Adversarial 40ms cut test on multi-word utterances: cut 2 frames (40ms) into a >=200ms word
        for s_sec, e_sec in spans[1:]:
            if e_sec - s_sec >= 0.20:
                cut_f = int(round(s_sec * 50.0)) + 2
                if 5 <= cut_f < T:
                    cand = extract_tail_boundary_candidates(
                        p_b[0, :cut_f].cpu(),
                        p_u[0, :cut_f].cpu(),
                        p_a[0, :cut_f].cpu(),
                        max_subword_holdback_frames=35,
                    )
                    cut40_total += 1
                    if cand.cut_in_unfinished_word:
                        cut40_hits += 1
                break

    def _f1(c: int) -> float:
        denom = 2 * tp[c] + fp[c] + fn[c]
        return (2.0 * tp[c] / denom) if denom > 0 else 0.0

    return {
        "onset_f1": _f1(0),
        "in_unfinished_f1": _f1(1),
        "speech_active_f1": _f1(2),
        "cut40ms_detection_acc": (cut40_hits / cut40_total) if cut40_total > 0 else 0.0,
        "cut40ms_samples": float(cut40_total),
    }


class ProbeTrainingLoss(torch.nn.Module):
    def __init__(self, probe: WordCompletenessProbe) -> None:
        super().__init__()
        self.probe = probe

    def forward(self, features, onset, unfinished, activity, mask):
        return self.probe.compute_loss(features, onset, unfinished, activity, valid_mask=mask)


def train_probe_from_features(
    items: Sequence[Tuple[torch.Tensor, List[Tuple[float, float]]]],
    *,
    encoder_dim: int,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-3,
    val_ratio: float = 0.1,
    seed: int = 42,
    distributed: bool = False,
) -> Tuple[WordCompletenessProbe, Dict[str, float]]:
    """Pure-tensor training entrypoint (also callable directly in unit/integration tests!)."""
    random.seed(seed)
    torch.manual_seed(seed)

    shuffled = list(items)
    random.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) >= 2 else 0
    val_items = shuffled[:n_val] if n_val > 0 else shuffled
    train_items = shuffled[n_val:] if n_val > 0 else shuffled

    train_ds = WhisperFeatureProbeDataset(train_items, random_right_cut=True)
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    sampler = DistributedSampler(train_ds, shuffle=True, seed=seed) if distributed else None
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        collate_fn=collate_probe_batch,
    )

    probe = WordCompletenessProbe(encoder_dim=encoder_dim, hidden_dim=256, kernel_size=3).to(device)
    loss_model = ProbeTrainingLoss(probe)
    if distributed:
        device_ids = [device.index] if device.type != "cpu" else None
        loss_model = DistributedDataParallel(loss_model, device_ids=device_ids)
        logger.info("PROBE_DDP rank=%d world=%d train_rows=%d val_rows=%d steps_per_epoch=%d",
                    rank, world_size, len(train_items), len(val_items), len(loader))
        random.seed(seed + rank)
        torch.manual_seed(seed + rank)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_score = -1.0
    best_state = None
    best_metrics: Dict[str, float] = {}
    global_step = 0

    for ep in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        probe.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            feats = batch["feats"].to(device)
            loss = loss_model(
                feats,
                batch["b_tgt"].to(device),
                batch["u_tgt"].to(device),
                batch["a_tgt"].to(device),
                batch["mask"].to(device),
            )
            loss_sum = loss.detach().float().clone()
            if distributed:
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            step_loss = float(loss_sum.item()) / world_size
            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite synchronized probe loss at step {global_step + 1}: {step_loss}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            global_step += 1
            total_loss += step_loss
            steps += 1
            if rank == 0 and distributed:
                logger.info("PROBE_OPTIMIZER_STEP world=%d epoch=%d step=%d loss=%.6f grad_norm=%.6f",
                            world_size, ep, global_step, step_loss, float(norm.item()))
        scheduler.step()
        if rank != 0:
            dist.barrier()
            continue

        metrics = evaluate_probe(probe, val_items, device)
        metrics["train_loss"] = total_loss / max(1, steps)
        combo = 0.4 * metrics["onset_f1"] + 0.4 * metrics["in_unfinished_f1"] + 0.2 * metrics["speech_active_f1"]
        logger.info(
            "Epoch %d/%d | loss=%.4f | onset_f1=%.3f | in_word_f1=%.3f | active_f1=%.3f | cut40ms_acc=%.3f",
            ep,
            epochs,
            metrics["train_loss"],
            metrics["onset_f1"],
            metrics["in_unfinished_f1"],
            metrics["speech_active_f1"],
            metrics["cut40ms_detection_acc"],
        )
        if combo >= best_score:
            best_score = combo
            best_metrics = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
        if distributed:
            dist.barrier()

    if best_state is not None:
        probe.load_state_dict(best_state)
    return probe, best_metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Stage 0a: Train 3-channel WordCompletenessProbe.")
    parser.add_argument("--manifest-jsonl", required=True, help="JSONL with wav_path & words[{start,end}]")
    parser.add_argument("--whisper-path", required=True, help="Path or HF ID for openai/whisper-large-v3")
    parser.add_argument("--output-ckpt", required=True, help="Output path for checkpoints/probe.pt")
    parser.add_argument("--cache-pt", default="", help="Optional cached Whisper features .pt path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--distributed-shards", default="")
    args = parser.parse_args()

    distributed = bool(args.distributed_shards)
    if distributed:
        if int(os.environ.get("WORLD_SIZE", "0")) != 24:
            raise ValueError("Distributed En→Zh probe requires exactly 24 ranks")
        dev = set_local_device(int(os.environ["LOCAL_RANK"]))
        if dev.type != "npu":
            raise RuntimeError(f"Expected a real NPU for distributed training, got {dev}")
        dist.init_process_group(backend="hccl")
        items = extract_distributed_features(args, dev)
    else:
        dev = resolve_device(args.device)
        items = extract_whisper_features_for_manifest(
            Path(args.manifest_jsonl), args.whisper_path, dev,
            max_samples=args.max_samples, cache_pt=Path(args.cache_pt) if args.cache_pt else None,
        )
    if not items:
        raise RuntimeError(f"No valid word-aligned utterances found in {args.manifest_jsonl}")

    enc_dim = int(items[0][0].shape[-1])
    probe, metrics = train_probe_from_features(
        items,
        encoder_dim=enc_dim,
        device=dev,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        distributed=distributed,
    )
    if distributed:
        rank = dist.get_rank()
        dist.destroy_process_group()
        if rank != 0:
            return

    out_path = Path(args.output_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": probe.state_dict(),
            "config": {"encoder_dim": enc_dim, "hidden_dim": 256, "kernel_size": 3},
            "metrics": metrics,
        },
        out_path,
    )
    logger.info("Saved 3-channel WordCompletenessProbe -> %s | metrics=%s", out_path, json.dumps(metrics))


if __name__ == "__main__":
    main()

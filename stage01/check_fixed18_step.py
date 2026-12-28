"""One optimizer step on two fixed18 smoke rows, followed by a fresh-process replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import set_local_device
from proposed_modules.joint_sft_checkpoint import PROTOCOL, save_joint_sft_checkpoint, sha256
from stage01.retain_schedule import load_plans
from stage01.retain_sft import RetainLoRA
from stage01.train_multiturn_sft import _write_json
from stage01.train_sft_v2 import LR, SEED, _audio, _read_rows, _require_exact, _touched_groups
from stage01.verify_fixed18 import _fingerprints, _fixed_snapshot


def update_once(trainer, rows, plans, before_weights):
    named = dict(trainer.named_parameters())
    groups = {
        "speech_adapter": [(n, p) for n, p in named.items() if n.startswith("backbone.speech_adapter.")],
        "lora": [(n, p) for n, p in named.items() if ".lora_" in n],
    }
    trainable = {n: p for n, p in named.items() if p.requires_grad}
    if set(trainable) != {n for members in groups.values() for n, _ in members}:
        raise RuntimeError("Unexpected trainable parameter set")
    initial = {n: p.detach().cpu().clone() for n, p in trainable.items()}
    frozen = {n: p._version for n, p in named.items() if not p.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=LR, fused=False, foreach=False)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for row in rows:
        wav, targets = _audio(row, trainer.backbone)
        loss = trainer(wav, targets, row["natural_end"], plans[row["id"]])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        losses.append(float(loss.detach()))
        (loss / len(rows)).backward()
    gradients = _touched_groups(groups, None)
    norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True)
    optimizer.step()
    updates = _touched_groups(groups, initial)
    if any(named[n].grad is not None or named[n]._version != v for n, v in frozen.items()):
        raise RuntimeError("Frozen parameter has gradient or changed")
    if not all(torch.isfinite(p.detach().cpu()).all() for p in trainable.values()):
        raise RuntimeError("Nonfinite updated parameters")
    after = _fingerprints(trainer.backbone)
    for key in ("whisper", "merged_qwen"):
        _require_exact(before_weights[key], after[key], key)
    optimizer.zero_grad(set_to_none=True)
    return dict(losses=losses, gradients=gradients, updates=updates, norm=float(norm), lr=LR,
                optimizer_steps=1, frozen_no_gradient_or_update=len(frozen), before=before_weights, after=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["update", "replay"])
    for key in ("manifest", "output-dir", "whisper-path", "qwen-path", "simulsense-dir",
                "retain-plan", "initial-identity"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    sys.modules.setdefault("bitsandbytes", None)
    device = set_local_device(0)
    if device.type != "npu" or torch.npu.device_count() != 1:
        raise RuntimeError("Require a single NPU")
    rows = _read_rows(args.manifest, 2)
    plans = load_plans(args.retain_plan, rows, mode="verify18")
    pin = json.loads(args.initial_identity.read_text())
    _require_exact([pin["manifest"], pin["plan"]], [sha256(args.manifest), sha256(args.retain_plan)])
    out = args.output_dir
    checkpoint = out / "step_1"
    update = args.mode == "update"
    if update:
        out.mkdir()
    torch.manual_seed(SEED)
    model = WhisperQwenSTModel.from_simulsense_dir(
        **PROTOCOL, device=device, whisper_path=str(args.whisper_path), qwen_path=str(args.qwen_path),
        simulsense_dir=str(args.simulsense_dir), joint_sft_checkpoint=None if update else str(checkpoint))
    if update:
        torch.manual_seed(SEED)
        trainer = RetainLoRA(model, rank=16, joint_adapter=True)
        initial = _fingerprints(model)
        _require_exact(pin["weights"], initial)
        stats = update_once(trainer, rows, plans, initial)
        _write_json(out / "step.json", stats)
        save_joint_sft_checkpoint(model, checkpoint, step=1, manifest_sha256=pin["manifest"])
    else:
        stats = json.loads((out / "step.json").read_text())
        meta = json.loads((checkpoint / "checkpoint.json").read_text())
        _require_exact([1, pin["manifest"]], [meta["optimizer_step"], meta["train_manifest_sha256"]])
        _require_exact(stats["after"], _fingerprints(model))
    model.eval()
    reductions = []
    with torch.no_grad():
        snapshots = [_fixed_snapshot(model, None, row, plans[row["id"]], reductions) for row in rows]
    _write_json(out / f"{args.mode}.json", dict(snapshots=snapshots, reductions=reductions))
    if not update:
        _require_exact(json.loads((out / "update.json").read_text())["snapshots"], snapshots)
        _write_json(out / "pass.json", dict(step=1, parameters_logits_free_audio_exact=True,
                                           checkpoint=sha256(checkpoint / "checkpoint.json")))
        print("STEP1_FIXED18_RELOAD_EXACT")


if __name__ == "__main__":
    main()

"""One frozen A-safety pass. Requires an already approved source panel, never writes a launch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from stage01.paired_safety import (MANIFEST, POLICY, STEP0, audit, check_turns, exhausted, publish,
                                   monitor_identity, require, sha256, source_cases)


def run(args):
    root, approval = args.root, args.approval_sha
    cases = source_cases(root, approval)
    manifest = root/"A_safety.jsonl"
    audit(manifest, root/"source.lock.json")
    require(sha256(args.step0/"checkpoint.json") == STEP0, "Not the approved zero-step model")
    evaluate(args, cases, root, "base", 0, args.step0, STEP0)


def evaluate(args, cases, folder, arm, step, checkpoint, digest):
    """Shared R18 decoder for the common initial model and the two paused arms."""
    root, approval = args.root, args.approval_sha
    manifest = root/"A_safety.jsonl"
    name = "baseline" if arm == "base" else arm
    sys.modules.setdefault("bitsandbytes", None)
    import torch
    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from proposed_modules.device_compat import set_local_device
    from proposed_modules.joint_sft_checkpoint import PROTOCOL
    from stage01.paired_preflight import check_initial
    from stage01.retain_sft import audio_digest
    from stage01.run_stage1_streaming import stream_single_utterance
    from stage01.train_probe import load_wav_segment

    device = set_local_device(0)
    require(device.type == "npu" and torch.npu.device_count() == 1, "Expected one NPU")
    publish(folder/f"{name}.started", dict(approval=approval, checkpoint=digest))
    torch.manual_seed(20261211)
    model = WhisperQwenSTModel.from_simulsense_dir(
        **PROTOCOL, device=device, whisper_path=str(args.whisper), qwen_path=str(args.qwen),
        simulsense_dir=str(args.simulsense), joint_sft_checkpoint=str(checkpoint))
    model.eval().requires_grad_(False)
    if arm == "base":
        check_initial(model)
    else:
        require(checkpoint.resolve() == (root/arm/f"step_{step}").resolve(), "Wrong monitor directory")
        before = monitor_identity(root, arm, step, digest, model)
    path = folder/f"{name}.turns"
    evidence = {}
    with torch.inference_mode(), path.open("x", encoding="utf-8", buffering=1) as stream:
        for case, r in zip(cases, map(json.loads, manifest.read_bytes().splitlines()), strict=True):
            wav = load_wav_segment(r["wav_path"], offset_sec=r["offset_sec"], duration_sec=r["duration_sec"])
            require(audio_digest(wav) == r["pcm_sha256"], "Source sample drift")
            last, _ = cases[case]
            _, turns = stream_single_utterance(model, wav, utt_id=r["id"], tgt_lang="zh",
                policy="fixed_holdback", chunk_ms=960, max_new_tokens=48, natural_end=True,
                fixed_quotas=[18]*last, probe=None, observer=None, enable_external_tail_truncation=False)
            for event in turns:
                print(json.dumps(event, ensure_ascii=False, allow_nan=False), file=stream)
            evidence[case] = dict(natural_end=True, body=[bool(t["accepted_text"].strip()) for t in turns],
                                  cap=[exhausted(t, i == last) for i, t in enumerate(turns)])
    path.chmod(0o400)
    if arm == "base":
        check_initial(model)
    report = dict(arm=arm, step=step, manifest=MANIFEST, approval=approval, checkpoint=digest,
                  policy=POLICY, cases=evidence, trajectory_sha=sha256(path))
    if arm != "base":
        after = monitor_identity(root, arm, step, digest, model)
        require(before == after, "Monitor changed during evaluation")
        report.update(monitor_before=before, monitor_after=after)
    check_turns(root, path, report)
    require(source_cases(root, approval) == cases, "Source review changed")
    require(sha256(checkpoint/"checkpoint.json") == digest, "Checkpoint changed during evaluation")
    print("UNSCORED", publish(folder/f"{name}.unscored.json", report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "step0", "whisper", "qwen", "simulsense"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--approval-sha", required=True)
    run(parser.parse_args())

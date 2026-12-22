"""Pinned zero-update teacher comparisons for the two fixed schedules."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import autocast_context, set_local_device
from proposed_modules.joint_sft_checkpoint import PROTOCOL, sha256
from stage01.retain_schedule import load_plans
from stage01.retain_sft import RetainLoRA, audio_digest, build_tree, encode_turns, reference_logits, tree_logits
from stage01.train_multiturn_sft import build_teacher_forced_input, _write_json
from stage01.train_sft_v2 import SEED, _audio, _read_rows, _require_exact
from stage01.verify_fixed18 import _check_positions, _digest, _fingerprints, _free

CONTROL = "3f75fd520aa730e54876458ae65cd9a46ed7af79cdf35c4747af7dc352045af0"
PLANS = {
    "fixed0": "aee944435a20ea623485fe2335894c4bea1f55fd585956addf573544f51257e9",
    "fixed18": "1901dbc6d43c6faa84031b6e3989f203e2b573d3af2bea035cc9c0f37b84694a",
}
STEP0 = "c91744871d328284bc894e28c27ec919eb799c0163da7093d3bcbe8e65621e06"
STEP1 = "be593fbaf69d072930b04b993fb07795bb354408e961211db472f0a173227310"
INITIAL = {
    "merged_qwen": "e93725ed1415aa95f0cb7e63f7d8aab6cf7c6b8b6282a0fd07690ae32daf1a51",
    "whisper": "b70383824b01c01e9340e5e91b4c81fb43e81acf87b791e454c2b9d3e27d8285",
    "speech_adapter": "6e3b9fa9401a046048c61a940074de514b72a5bde322e57743590c4cb567564e",
    "new_lora": "021598a548487ca61a77f452910f4672817121746c833ab8ed601a64ef4eb832",
}


def check_initial(model):
    weights = _fingerprints(model)
    if SEED != 20261211 or {k: v["sha256"] for k, v in weights.items()} != INITIAL:
        raise RuntimeError("Common step_0 identity mismatch")
    return weights


def late_run(row, plan):
    run = []
    for t, rec in zip(row["turns"], plan["turns"], strict=True):
        if rec["encoder_start_sample"] > 0 and t["turn_index"] >= 17 and not t["target_text"]:
            run.append(t["turn_index"])
        elif len(run) >= 2 and any(c.isalnum() for c in t["target_text"]):
            return run, t["turn_index"]
        else:
            run = []
    return [], None


def compare(logits, ref, labels):
    a, b = (x.detach().cpu().float() for x in (logits, ref))
    if a.shape != b.shape or a.ndim != 2 or len(a) != len(labels):
        raise ValueError("Incorrect logit dimensions")
    y = labels.cpu()
    error = (a-b).abs().amax(1)
    if not torch.isfinite(error).all():
        raise RuntimeError("Nonfinite teacher logits")
    ce = [F.cross_entropy(x.double(), y, reduction="none") for x in (a, b)]
    return dict(max_abs=error.max().item(), per_position=error.tolist(),
                top1=[x.argmax(1).tolist() for x in (a, b)],
                flips=int((a.argmax(1) != b.argmax(1)).sum()),
                ce=[v.mean().item() for v in ce], per_token_ce=[v.tolist() for v in ce],
                hashes=[_digest([("logits", x)])["sha256"] for x in (a, b)])


def check_sample(model, trainer, row, plan, zero):
    wav, turns = _audio(row, model)
    if audio_digest(wav) != plan["pcm_sha256"]:
        raise RuntimeError("Changed waveform")
    if zero:
        loss, system, parts, tree, logits = trainer(wav, turns, row["natural_end"], plan, return_evidence=True)
        if not loss.requires_grad or not model.llm.get_base_model().model.recompute_retain_layers:
            raise RuntimeError("Expected the trainable recomputation path")
    else:
        with torch.no_grad():
            system, parts = encode_turns(model, wav, turns, row["natural_end"], plan["turns"])
            tree = build_tree(system, parts)
            logits = tree_logits(model, tree)
    with torch.no_grad():
        gold = [i for _, ids in turns for i in [*ids, model._im_end_id]]
        _require_exact(gold, tree.labels.tolist())
        if zero:
            ordinary, positions, labels = build_teacher_forced_input(model, wav, turns, natural_end=row["natural_end"])
            _require_exact([ordinary, positions, labels], [tree.inputs, tree.predict, tree.labels])
            if tree.branches or tree.positions.tolist() != [list(range(ordinary.shape[1]))]:
                raise RuntimeError("Zero-retain tree has a fork or position drift")
            with autocast_context(model.device, model.dtype):
                ref = model.llm(inputs_embeds=ordinary, logits_to_keep=positions, use_cache=False,
                                return_dict=True).logits.squeeze(0)
        else:
            _check_positions(system, parts, tree)
            ref = reference_logits(model, system, parts)
        stats = compare(logits, ref, tree.labels)
        run, recovery = late_run(row, plan)
        result = dict(id=row["id"], samples=len(wav), natural_end=row["natural_end"], labels=gold,
                      positions=tree.predict.tolist(), comparison=stats, blank_run=run, recovery=recovery,
                      plan=plan["turns"], label_match=True)
        if not zero:
            if not run or len(wav) <= 288000:
                raise RuntimeError("Missing late empty run")
            teacher = {"speech": [_digest([("speech", t.speech)]) for t in parts]}
            result["free"] = _free(model, row, wav, plan, teacher)
            result["speech"] = teacher["speech"]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixed0", "fixed18"))
    for name in ("manifest", "plan", "checkpoint", "whisper", "qwen", "simulsense", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    sys.modules.setdefault("bitsandbytes", None)
    zero = args.mode == "fixed0"
    meta = args.checkpoint / "checkpoint.json"
    if (sha256(args.manifest) != CONTROL or sha256(args.plan) != PLANS[args.mode]
            or sha256(meta) != (STEP0 if zero else STEP1)):
        raise ValueError("Preflight input hash mismatch")
    rows = _read_rows(args.manifest, 8000)
    plans = load_plans(args.plan, rows, mode=args.mode)
    from stage01.fixed18_ddp_smoke import smoke_batch
    batch = smoke_batch(rows)
    long = next(r for r in batch if late_run(r, plans[r["id"]])[0] and r["duration_sec"] > 18)
    selected = [long]
    if zero:
        selected.append(next(r for r in batch if r["natural_end"] != long["natural_end"] and len(r["turns"]) >= 3))
    device = set_local_device(0)
    if device.type != "npu" or torch.npu.device_count() != 1:
        raise RuntimeError("Single NPU required")
    torch.manual_seed(SEED)
    model = WhisperQwenSTModel.from_simulsense_dir(
        **PROTOCOL, device=device, whisper_path=str(args.whisper), qwen_path=str(args.qwen),
        simulsense_dir=str(args.simulsense), joint_sft_checkpoint=None if zero else str(args.checkpoint))
    trainer = None
    if zero:
        torch.manual_seed(SEED)
        trainer = RetainLoRA(model, rank=16, joint_adapter=True)
        weights = check_initial(model)
        for name, digest in json.loads(meta.read_text())["files_sha256"].items():
            if sha256(args.checkpoint/name) != digest:
                raise RuntimeError("Archived step_0 changed")
    else:
        weights = _fingerprints(model)
    controls = [check_sample(model, trainer, r, plans[r["id"]], zero) for r in selected]
    _require_exact(weights, _fingerprints(model))
    _write_json(args.output, dict(mode=args.mode, updates=0, checkpoint=sha256(meta), manifest=CONTROL,
                                  plan=sha256(args.plan), weights=weights, controls=controls))
    for c in controls:
        a = c["comparison"]
        if a["max_abs"] > .5 or abs(a["ce"][0]-a["ce"][1]) > .05 or (zero and a["flips"]):
            raise RuntimeError("Teacher comparison outside the preflight bounds")
    print("ZERO_UPDATE_OK", args.mode, sha256(args.output), flush=True)


if __name__ == "__main__":
    main()

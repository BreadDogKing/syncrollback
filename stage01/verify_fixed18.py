"""Single-device, zero-update gate for a fixed 18-frame training and replay plan."""
from __future__ import annotations

import hashlib
import json
import math
from unittest.mock import patch

import torch
from torch.nn import functional as F

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.device_compat import set_local_device
from proposed_modules.joint_sft_checkpoint import save_joint_sft_checkpoint, sha256
from stage01.retain_schedule import CHUNK, FRAME, load_plans
from stage01.retain_sft import RetainLoRA, audio_digest, build_tree, encode_turns, reference_logits, tree_logits
from stage01.run_stage1_streaming import stream_single_utterance
from stage01.train_multiturn_sft import _write_json
from stage01.train_sft_v2 import SEED, _audio, _read_rows, _require_exact


def _digest(named):
    """Length-delimited tensor identities, independent of checkpoint container metadata."""
    digest = hashlib.sha256()
    count = 0
    for name, value in named:
        meta = json.dumps([name, str(value.dtype), list(value.shape)]).encode()
        digest.update(len(meta).to_bytes(8, "big"))
        digest.update(meta)
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        count += 1
    if not count:
        raise ValueError("Empty parameter group")
    return {"sha256": digest.hexdigest(), "tensors": count}


def _fingerprints(model, *, checkpoint_keys=False):
    speech = model.speech_adapter.named_parameters()
    lora = ((n, p) for n, p in model.llm.named_parameters() if ".lora_" in n)
    if checkpoint_keys:
        # Match exported PEFT names and safetensors key order. Keep INITIAL unchanged.
        from peft import get_peft_model_state_dict
        speech = sorted(model.speech_adapter.state_dict().items())
        lora = sorted(get_peft_model_state_dict(model.llm, save_embedding_layers=False).items())
    return {
        "merged_qwen": _digest((n, p) for n, p in model.llm.named_parameters() if ".lora_" not in n),
        "whisper": _digest(model.speech_encoder.named_parameters()),
        "speech_adapter": _digest(speech),
        "new_lora": _digest(lora),
    }


def _check_receipts(audits, rows, natural_end):
    if len(audits) != len(rows):
        raise RuntimeError("Mismatched turn count")
    for actual, row in zip(audits, rows):
        expected = dict(
            policy="fixed_holdback", turn_idx=row["index"], new_start_sample=row["start"],
            end_sample=row["end"], is_final_turn=row["final"],
            end_of_speech_prompt=row["final"] and natural_end,
            llm_draft_frames=row["size"], raw_slice_start_sample=row["commit_start"],
            llm_draft_start_sample=row["commit_start"], received_start_sample=row["commit_start"],
            encoder_start_sample=row["encoder_start_sample"], raw_start_frame=row["raw_start_frame"],
            raw_end_frame=row["raw_end_frame"], rounding_samples=row["rounding_samples"],
            committed_audio_frames=row["commit"], R_frames=row["retain"],
            actual_resubmitted_old_frames=row["carry"], llm_old_end_sample=row["start"],
            carried_samples=row["carry"] * FRAME, external_rule_truncated=False, truncated_suffix=[],
        )
        if (any(actual[key] != val for key, val in expected.items())
                or actual["raw_draft_ids"] != actual["accepted_ids"]
                or row["retain"] != (0 if row["final"] else 18)
                or row["carry"] != (18 if row["index"] else 0)):
            raise RuntimeError(f"Fixed R=18 inference drift at turn {row['index']}")


def _check_positions(system, parts, tree):
    physical = logical = int(system.shape[1])
    indices, absolute, labels = [], [], []
    for part in parts:
        total = part.prefix.shape[1] + part.speech.shape[1] + part.close.shape[1]
        start = total - part.close.shape[1] + part.suffix_size - 1
        indices.extend(range(physical + start, physical + start + len(part.labels)))
        absolute.extend(range(logical + start, logical + start + len(part.labels)))
        labels.extend(part.labels)
        logical += total - part.retain
        physical += total + (part.close.shape[1] if part.retain else 0)
    if (tree.predict.tolist() != indices or tree.positions.cpu()[0, indices].tolist() != absolute
            or tree.labels.tolist() != labels or tree.mask.ndim != 4
            or tree.mask.shape[-2:] != (physical, physical) or len(tree.branches) != len(parts) - 1):
        raise RuntimeError("Wrong teacher positions, labels, mask or branch count")
    return absolute


def _teacher(model, trainer, row, plan, wav, targets, reductions):
    natural = row["natural_end"]
    if audio_digest(wav) != plan["pcm_sha256"]:
        raise RuntimeError("Verification waveform changed")
    if trainer is not None:
        # Keep autograd and recomputation on for the actual training forward, without updating weights.
        loss, system, parts, tree, logits = trainer(wav, targets, natural, plan, return_evidence=True)
        if not loss.requires_grad:
            raise RuntimeError("Expected trainable RetainLoRA graph")
    else:
        system, parts = encode_turns(model, wav, targets, natural, plan["turns"])
        tree = build_tree(system, parts)
        logits = tree_logits(model, tree)
        loss = F.cross_entropy(logits.float(), tree.labels)
    with torch.no_grad():
        absolute = _check_positions(system, parts, tree)
        if tree.labels.tolist() != [y for _, ids in targets for y in [*ids, model._im_end_id]]:
            raise RuntimeError("Teacher labels do not match manifest")
        for part, receipt in zip(parts, plan["turns"]):
            prefix, suffix = model._streaming_user_audio_prompt_embeds(
                "zh", is_final_turn=natural and receipt["final"])
            _require_exact([prefix.cpu(), suffix.cpu()], [part.prefix.cpu(), part.close[:, :part.suffix_size].cpu()])
        ref = reference_logits(model, system, parts)
        ref_loss = F.cross_entropy(ref.float(), tree.labels)
        packed, serial = logits.detach().cpu().float(), ref.detach().cpu().float()
        # NPU FP32 reduction order may vary even for byte-identical logits.
        # Keep both native losses separately and compare deterministic host reductions on reload.
        labels = tree.labels.cpu()
        host_loss = F.cross_entropy(packed.double(), labels).item()
        host_ref = F.cross_entropy(serial.double(), labels).item()
        reductions.append(dict(id=row["id"], native=loss.item(), native_reference=ref_loss.item(),
                               host=host_loss, host_reference=host_ref,
                               delta=loss.item()-host_loss, delta_reference=ref_loss.item()-host_ref))
        if (not math.isclose(loss.item(), host_loss, rel_tol=1e-6, abs_tol=1e-6)
                or not math.isclose(ref_loss.item(), host_ref, rel_tol=1e-6, abs_tol=1e-6)):
            raise RuntimeError("Device and host cross-entropies disagree")
        error = (packed - serial).abs().amax(dim=1)
        top, golden = packed.argmax(1), serial.argmax(1)
        if (not torch.isfinite(error).all() or not math.isfinite(loss.item())
                or not math.isfinite(ref_loss.item()) or error.max().item() > .5
                or abs(ref_loss.item() - loss.item()) > .05):
            raise RuntimeError(f"Teacher comparison exceeds prior BF16 bound: {error.tolist()}")
        return dict(loss=host_loss, reference_loss=host_ref,
                    mask_shape=list(tree.mask.shape), branches=[list(x) for x in tree.branches],
                    teacher_ids=tree.labels.tolist(), positions=tree.predict.tolist(), logical_positions=absolute,
                    max_abs=error.max().item(), per_position_max_abs=error.tolist(),
                    top1=top.tolist(), reference_top1=golden.tolist(), flips=int((top != golden).sum()),
                    logits=_digest([("packed", packed), ("serial", serial)]),
                    speech=[_digest([("speech", x.speech)]) for x in parts])


@torch.no_grad()
def _free(model, row, wav, plan, teacher):
    prompts, speech, commits = [], [], []
    original_prompt = model._streaming_user_audio_prompt_embeds
    original_commit = model.commit_turn
    original_draft = model.draft_turn

    def prompt(*args, **kwargs):
        prompts.append(kwargs["is_final_turn"])
        return original_prompt(*args, **kwargs)

    def draft(**kwargs):
        if kwargs.get("observer") is not None:
            raise RuntimeError("Observer must remain off")
        speech.append(_digest([("speech", kwargs["adapted_speech_embeds"])]))
        return original_draft(**kwargs)

    def commit(**kwargs):
        result = original_commit(**kwargs)
        span = kwargs["state"].turn_spans[-1]
        commits.append(list(span.source_frame_span))
        return result

    with patch.object(model, "_streaming_user_audio_prompt_embeds", prompt), \
            patch.object(model, "draft_turn", draft), patch.object(model, "commit_turn", commit):
        instance, audits = stream_single_utterance(
            model, wav, utt_id=row["id"], tgt_lang="zh", policy="fixed_holdback", chunk_ms=960,
            fixed_quotas=[18] * (len(plan["turns"]) - 1), natural_end=row["natural_end"],
            max_new_tokens=48, probe=None, observer=None, enable_external_tail_truncation=False,
        )
    _check_receipts(audits, plan["turns"], row["natural_end"])
    expected_prompts = [r["final"] and row["natural_end"] for r in plan["turns"] for _ in range(2)]
    expected_commits = [[r["commit_start"] // FRAME, r["commit_start"] // FRAME + r["commit"]]
                        for r in plan["turns"]]
    if prompts != expected_prompts or commits != expected_commits or speech != teacher["speech"]:
        raise RuntimeError(f"Prompt/audio/map mismatch: {prompts}, {commits}, {speech}")
    keys = ("turn_idx", "is_final_turn", "end_of_speech_prompt", "received_start_sample", "new_start_sample",
            "end_sample", "encoder_start_sample", "raw_slice_start_sample", "actual_resubmitted_old_frames",
            "llm_draft_frames", "committed_audio_frames", "R_frames", "rounding_samples",
            "raw_draft_ids", "accepted_ids", "accepted_text", "stop_reason", "external_rule_truncated")
    return dict(prediction=instance["prediction"], policy="fixed_holdback", prompts=prompts,
                committed_frame_spans=commits, actions=[{k: a[k] for k in keys} for a in audits])


def _fixed_snapshot(model, trainer, row, plan, reductions=None):
    wav, turns = _audio(row, model)
    teacher = _teacher(model, trainer, row, plan, wav, turns, reductions if reductions is not None else [])
    return dict(id=row["id"], natural_end=row["natural_end"], schedule=plan["turns"],
                teacher=teacher, free=_free(model, row, wav, plan, teacher))


def verify(args, model_args, dataset_sha):
    with args.manifest.open(encoding="utf-8") as f:
        size = sum(1 for _ in f)
    rows = _read_rows(args.manifest, size)
    plans = load_plans(args.retain_plan, rows, mode="verify18")
    if (not any(r["natural_end"] and len(r["turns"]) >= 3
                and 0 < r["turns"][-1]["end_sample"] % CHUNK < CHUNK - FRAME // 2 for r in rows)
            or not any(not r["natural_end"] and len(r["turns"]) >= 3 for r in rows)):
        raise ValueError("Require natural short tail and artificial crop, each >=3 turns")
    device = set_local_device(0)
    if device.type != "npu" or torch.npu.device_count() != 1:
        raise RuntimeError("Single NPU required for verification")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "step_0"
    reload = args.mode == "reload18"
    torch.manual_seed(SEED)
    model = WhisperQwenSTModel.from_simulsense_dir(
        **model_args, device=device, joint_sft_checkpoint=str(checkpoint) if reload else None)
    trainer = None
    if not reload:
        torch.manual_seed(SEED)
        trainer = RetainLoRA(model, rank=16, joint_adapter=True)
    model.eval()
    identity = dict(manifest=dataset_sha, plan=sha256(args.retain_plan), weights=_fingerprints(model),
                    base="base_v2", model_args=model_args, seed=SEED, rank=16, alpha=32,
                    optimizer_steps=0, dtype=str(model.dtype), attention=model.llm.config._attn_implementation)
    if model.dtype != torch.bfloat16 or identity["attention"] != "sdpa":
        raise RuntimeError("Expected BF16 SDPA")
    _write_json(out / f"{args.mode}_identity.json", identity)
    if args.mode != "verify18":
        _require_exact(json.loads((out / "verify18_identity.json").read_text()), identity)
    if args.mode == "init18":
        print("R18_SECOND_INITIALIZATION_EXACT", flush=True)
        return
    reductions = []
    snapshots = [_fixed_snapshot(model, trainer, row, plans[row["id"]], reductions) for row in rows]
    _write_json(out / f"{args.mode}_reductions.json", {"losses": reductions})
    _write_json(out / f"{args.mode}.json", {"snapshots": snapshots})
    if not reload:
        save_joint_sft_checkpoint(model, checkpoint, step=0, manifest_sha256=dataset_sha)
        print("R18_SNAPSHOT_SAVED", flush=True)
        return
    _require_exact(json.loads((out / "init18_identity.json").read_text()), identity)
    _require_exact(json.loads((out / "verify18.json").read_text())["snapshots"], snapshots)
    _write_json(out / "fixed18_pass.json", dict(
        snapshots_exact=True, checkpoint_sha256=sha256(checkpoint / "checkpoint.json"), **identity,
        checks=[dict(id=s["id"], natural_end=s["natural_end"], max_abs=s["teacher"]["max_abs"],
                     top1_flips=s["teacher"]["flips"], supervised=len(s["teacher"]["top1"]),
                     actual_received=[a["actual_resubmitted_old_frames"] for a in s["free"]["actions"]])
                for s in snapshots]))
    print("R18_DUAL_VIEW_RELOAD_EXACT", flush=True)

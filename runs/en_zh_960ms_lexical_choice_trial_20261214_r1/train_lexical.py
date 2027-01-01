"""Matched short NPU trial: weight only the reviewed lexical preference."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import socket
import sys

from lexical_schedule import ACCUM, ARMS, PEAK_LR, SEED, STEPS, WORLD, matched_schedule


RUN = Path(__file__).resolve().parent
RUNS = RUN.parent
GUARDED = RUNS / "en_zh_960ms_guarded_coverage_trial_20261213_r1"
ANCHOR = GUARDED / "npu_run/guarded/step_508"
ANCHOR_SHA = "f727a45056758db5804cfe4481590dda84adf3afd977a1d06748cb57e190b9bc"
MANIFEST = RUNS / "en_zh_960ms_sft_short_window_20261213_r1/train.jsonl"
MANIFEST_SHA = "3f75fd520aa730e54876458ae65cd9a46ed7af79cdf35c4747af7dc352045af0"
TOKENIZER = Path.home() / "models/Qwen3-8B/tokenizer.json"
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
ADMISSION = RUNS / "en_zh_960ms_lexical_training_admission_20261214_r1/npu_run"
RESULT_STEP = 508 + STEPS
CHUNK = 15_360
PRIMARY_CONTRACT = RUN / "PRIVATE_primary_contract.json"
ADDITIONAL_EVAL = (
    "en_zh_960ms_fresh_fact_candidates_20261213_r2/PRIVATE_fact_semantic_seed.jsonl",
    "en_zh_960ms_voiced_wait_guard_20261213_r1/PRIVATE_unseen_wait_guard_eval.jsonl",
    "en_zh_960ms_fact_release_stock_20261213_r1/PRIVATE_unseen_voiced_wait_additions.jsonl",
    "en_zh_960ms_midstall_fact_replay_20261213_r1/PRIVATE_voiced_wait_cases.jsonl",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def primary_fingerprint(wav, turns):
    return {"pcm_sha256": sha256(wav.astype("<f4", copy=False).tobytes()).hexdigest(),
            "target_sha256": sha256(json.dumps(turns, separators=(",", ":")).encode()).hexdigest()}


def freeze_primary(plan, manifest):
    from tokenizers import Tokenizer
    from stage01.train_probe import load_wav_segment

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    records = {}
    for position in sorted(map(int, plan["expected_main_labels"])):
        row = manifest[position]
        wav = load_wav_segment(row["wav_path"], offset_sec=row["offset_sec"], duration_sec=row["duration_sec"])
        turns = [(turn["end_sample"], tokenizer.encode(turn["target_text"], add_special_tokens=False).ids) for turn in row["turns"]]
        if len(wav) != turns[-1][0]:
            raise ValueError(f"Unexpected primary PCM boundary: {row['id']}")
        records[str(position)] = primary_fingerprint(wav, turns)
    with PRIMARY_CONTRACT.open("x", encoding="utf-8") as stream:
        json.dump(records, stream, sort_keys=True, indent=2)
    print("LEXICAL_PRIMARY_CONTRACT", len(records), digest(PRIMARY_CONTRACT), flush=True)


def load_plan(*, check_pcm):
    from tokenizers import Tokenizer

    sys.path.insert(0, str(RUNS / "en_zh_960ms_lexical_relation_stock_20261214_r1"))
    from prepare_relations import excluded_talks
    from replay_pairs import read_pair

    for path, expected in ((ANCHOR / "checkpoint.json", ANCHOR_SHA), (MANIFEST, MANIFEST_SHA), (TOKENIZER, TOKENIZER_SHA)):
        if digest(path) != expected:
            raise ValueError(f"Frozen dependency drift: {path.name}")
    records_path = ADMISSION / "PRIVATE_training_candidates.jsonl"
    parity_path = ADMISSION / "PRIVATE_admission.jsonl"
    candidates = jsonl(records_path)
    parity = {row["id"]: row for row in jsonl(parity_path)}
    summary = json.loads((ADMISSION / "summary.json").read_bytes())
    if (summary["tolerance"] != 0.25 or summary["confirm50_opened"] or summary["weights_modified"] or
            len(candidates) != summary["pairs"] or set(parity) != {case["id"] for case in candidates}):
        raise ValueError("Incomplete frozen admission evidence")
    cases = {case["id"]: case for case in candidates if parity[case["id"]]["eligible"]}
    if set(cases) != set(summary["eligible"]) or len(cases) < 4:
        raise ValueError("Missing four observed and parity-verified training cases")
    forbidden = excluded_talks()
    for name in ADDITIONAL_EVAL:
        forbidden.update(row.get("talk_id", row.get("talk")) for row in jsonl(RUNS / name))
    manifest = jsonl(MANIFEST)
    owners = [Path(row["wav_path"]).stem for row in manifest]
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    pcm = {}
    for ident, case in cases.items():
        result = parity[ident]
        source = manifest[case["train_position"]]
        originals = source["turns"][:case["write_round"]]
        if (result["native_winner"] != case["rejected_id"] or result["teacher_winner"] != case["rejected_id"] or
                not 0 <= result["max_relevant_logit_drift"] <= 0.25 or not result["native_delta"] < 0 or
                not result["teacher_delta"] < 0 or case["review_class"] != "semantic" or source["id"] != ident or
                round(source["offset_sec"] * 16_000) != case["offset_sample"] or source["wav_path"] != case["wav_path"] or
                len(originals) != case["write_round"] or originals[-1]["end_sample"] != case["after_samples"] or
                originals[-1]["is_final_turn"] or [row["target_text"] for row in originals[:-1]] != case["history_texts"]):
            raise ValueError(f"Training candidate source or lexical fork drift: {ident}")
        if check_pcm:
            pcm[ident] = read_pair(case)
    schedule = matched_schedule(owners, {ident: case["talk_id"] for ident, case in cases.items()}, forbidden)
    expected = {}
    for step in schedule:
        for positions in step["main"]:
            for position in positions:
                encoded = tokenizer.encode_batch([turn["target_text"] for turn in manifest[position]["turns"]], add_special_tokens=False)
                expected[str(position)] = sum(len(body.ids) + 1 for body in encoded)
    plan = {"schedule": schedule, "expected_main_labels": expected, "main_labels_total": sum(expected.values()),
            "anchor_sha256": ANCHOR_SHA, "manifest_sha256": MANIFEST_SHA, "admitted_sha256": digest(records_path),
            "parity_sha256": digest(parity_path), "arms": ARMS, "peak_lr": PEAK_LR, "confirm50_opened": False}
    return plan, manifest, cases, pcm


def rank_run(arm, output, rank):
    import numpy as np

    sys.path.insert(0, str(GUARDED))
    sys.modules.setdefault("bitsandbytes", None)
    import torch
    from torch.nn.parallel import DistributedDataParallel

    from proposed_modules.device_compat import set_local_device
    from proposed_modules.joint_sft_checkpoint import save_joint_sft_checkpoint
    from stage01.lexical_choice_objective import lexical_choice_loss, nonfinal_lexical_logits, observed_lexical_choice
    from stage01.train_recovery_sft import RecoveryTrainer
    from stage01.train_sft_v2 import _audio, _touched_groups
    from train_guarded import load_checkpoint

    class LexicalTrainer(RecoveryTrainer):
        def forward(self, wav, turns, natural_end=False, *, lexical=None):
            if lexical is None:
                return super().forward(wav, turns, natural_end)
            if natural_end:
                raise ValueError("Lexical target cannot be at a final signal")
            logits = nonfinal_lexical_logits(self.model, wav, turns)
            return lexical_choice_loss(logits, preferred=lexical[0], rejected=lexical[1])

    plan, manifest, cases, pcm = load_plan(check_pcm=True)
    plan_path = RUN / "PRIVATE_plan.json"
    if plan != json.loads(plan_path.read_bytes()):
        raise ValueError("Live lexical schedule differs from its frozen plan")
    primary_contract = json.loads(PRIMARY_CONTRACT.read_bytes())
    if set(plan["expected_main_labels"]) != set(primary_contract):
        raise ValueError("Frozen primary schedule fingerprint coverage differs")
    device = set_local_device(rank)
    if device.type != "npu":
        raise RuntimeError("Lexical trial requires the real eight-NPU node")
    torch.manual_seed(SEED)
    torch.distributed.init_process_group(backend="hccl")
    try:
        model = load_checkpoint(device, ANCHOR)
        trainer = LexicalTrainer(model)
        ddp = DistributedDataParallel(trainer, device_ids=[rank], broadcast_buffers=False)
        named = dict(model.named_parameters())
        trainable = [parameter for parameter in named.values() if parameter.requires_grad]
        initial = {name: parameter.detach().cpu().clone() for name, parameter in named.items() if parameter.requires_grad}
        frozen = {name: parameter._version for name, parameter in named.items() if not parameter.requires_grad}
        optimizer = torch.optim.AdamW(trainable, lr=PEAK_LR, fused=False, foreach=False)
        output.mkdir(exist_ok=True)

        def backward(loss, coefficient):
            loss_value = float(loss.detach())
            if not isfinite(loss_value):
                raise RuntimeError("Nonfinite lexical trial loss")
            (loss * coefficient).backward()
            return loss_value

        with (output / f"rank_{rank}.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
            for entry in plan["schedule"]:
                step = entry["step"]
                optimizer.zero_grad(set_to_none=True)
                case = cases[entry["aux"][rank]]
                exact = [model.tokenizer.encode(text, add_special_tokens=False) for text in case["history_texts"]]
                shared, preferred, rejected = observed_lexical_choice(case["preferred_ids"], case["rejected_ids"], case["native_ids"],
                                                                      stop_token_ids=model._stop_token_ids)
                if exact != case["history_token_ids"] or (list(shared), preferred, rejected) != (
                        case["shared_ids"], case["preferred_id"], case["rejected_id"]):
                    raise RuntimeError("Live lexical history or target drift")
                wav = np.frombuffer(pcm[case["id"]], dtype="<i2").astype(np.float32) / 32768.0
                turns = [(CHUNK * index, ids) for index, ids in enumerate([*exact, list(shared)], 1)]
                with ddp.no_sync():
                    lexical = backward(ddp(wav, turns, lexical=(preferred, rejected)), ARMS[arm])
                isolated = None
                if step == 1:
                    if ARMS[arm] > 0:
                        isolated = _touched_groups(trainer.groups, None)
                    elif any(parameter.grad is not None and bool(parameter.grad.count_nonzero()) for parameter in trainable):
                        raise RuntimeError("Zero lexical weight changed the control gradient")
                main = []
                for accumulation, position in enumerate(entry["main"][rank], 1):
                    sample = manifest[position]
                    wav, turns = _audio(sample, model)
                    fingerprints = primary_fingerprint(wav, turns)
                    if fingerprints != primary_contract[str(position)]:
                        raise RuntimeError("Primary normalized PCM or exact target fingerprint drift")
                    with ddp.no_sync() if accumulation < ACCUM else nullcontext():
                        loss, labels = ddp(wav, turns, sample["natural_end"])
                        value = backward(loss, 1 / ACCUM)
                    if labels != plan["expected_main_labels"][str(position)]:
                        raise RuntimeError("Primary target count drift")
                    main.append({"position": position, "id": sample["id"], "labels": labels, "loss": value, **fingerprints})
                gradient = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
                if not isfinite(gradient) or gradient <= 0:
                    raise RuntimeError("Missing finite lexical-trial gradient")
                rate = PEAK_LR * (0.5 if step in (1, STEPS) else 1.0)
                record = {"step": step, "lr": rate, "grad_norm": gradient, "main": main,
                          "lexical": {"id": case["id"], "pcm_sha256": case["after_sha256"], "loss": lexical,
                                      "preferred_id": preferred, "rejected_id": rejected, "weight": ARMS[arm]}}
                if step == 1:
                    record["gradients"] = _touched_groups(trainer.groups, None)
                    record["isolated_lexical_gradients"] = isolated
                for group in optimizer.param_groups:
                    group["lr"] = rate
                optimizer.step()
                if step == 1:
                    record["updates"] = _touched_groups(trainer.groups, initial)
                    initial.clear()
                    if any(named[name].grad is not None or named[name]._version != version for name, version in frozen.items()):
                        raise RuntimeError("Frozen parameters changed")
                    record["frozen_unchanged"] = True
                ledger.write(json.dumps(record, allow_nan=False) + "\n")
                print(f"LEXICAL_TRIAL_STEP {arm} rank={rank} step={step}/{STEPS} grad_norm={gradient:.6f}", flush=True)
        torch.distributed.barrier()
        if rank == 0:
            checkpoint = output / f"step_{RESULT_STEP}"
            save_joint_sft_checkpoint(model, checkpoint, step=RESULT_STEP, manifest_sha256=MANIFEST_SHA)
            with (output / "training_summary.json").open("x", encoding="utf-8") as stream:
                json.dump({"arm": arm, "steps": STEPS, "plan_sha256": digest(plan_path), "checkpoint_sha256": digest(checkpoint / "checkpoint.json"),
                           "confirm50_opened": False}, stream, indent=2, allow_nan=False)
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--freeze-primary", action="store_true")
    options = parser.parse_args()
    if options.freeze_primary:
        plan, manifest, _, _ = load_plan(check_pcm=True)
        if plan != json.loads((RUN / "PRIVATE_plan.json").read_bytes()):
            raise ValueError("Primary audio contract requires the frozen plan")
        freeze_primary(plan, manifest)
    elif options.arm is None and options.output is None:
        plan, _, _, _ = load_plan(check_pcm=True)
        with (RUN / "PRIVATE_plan.json").open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, sort_keys=True, indent=2, allow_nan=False)
        print("LEXICAL_TRIAL_PLAN", plan["main_labels_total"], digest(RUN / "PRIVATE_plan.json"), flush=True)
    else:
        rank = int(os.environ.get("RANK", "-1"))
        if (options.arm is None or options.output is None or socket.gethostname().split(".", 1)[0] == "review-npu-node" or
                int(os.environ.get("WORLD_SIZE", "0")) != WORLD or not 0 <= rank < WORLD or rank != int(os.environ.get("LOCAL_RANK", "-1"))):
            raise RuntimeError("Lexical trial requires one eligible eight-NPU node and an arm output")
        rank_run(options.arm, options.output, rank)

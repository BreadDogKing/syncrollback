"""Verify the matched optimizer ledger and replay untouched mechanism panels."""

import argparse
from collections import Counter
import gc
import json
from math import isfinite
from pathlib import Path
import sys

from lexical_schedule import ACCUM, ARMS, PEAK_LR, STEPS, WORLD
from train_lexical import ANCHOR, GUARDED, MANIFEST_SHA, PRIMARY_CONTRACT, RESULT_STEP, RUN, RUNS, digest, jsonl, load_plan


WAIT_EVAL = RUNS / "en_zh_960ms_voiced_wait_guard_20261213_r1/PRIVATE_unseen_wait_guard_eval.jsonl"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_training(output, plan, manifest, cases):
    totals, first_losses = {}, {}
    primary = json.loads(PRIMARY_CONTRACT.read_bytes())
    for arm, weight in ARMS.items():
        folder = output / arm
        checkpoint = folder / f"step_{RESULT_STEP}"
        metadata = json.loads((checkpoint / "checkpoint.json").read_bytes())
        report = json.loads((folder / "training_summary.json").read_bytes())
        checksum = digest(checkpoint / "checkpoint.json")
        require(metadata["train_manifest_sha256"] == MANIFEST_SHA and metadata["optimizer_step"] == RESULT_STEP and
                set(metadata["files_sha256"]) == {"lora/adapter_config.json", "lora/adapter_model.safetensors", "speech_adapter.safetensors"} and
                all(digest(checkpoint / name) == expected for name, expected in metadata["files_sha256"].items()) and
                report == {"arm": arm, "steps": STEPS, "plan_sha256": digest(RUN / "PRIVATE_plan.json"),
                           "checkpoint_sha256": checksum, "confirm50_opened": False}, f"Incomplete {arm} checkpoint")
        labels, visits, aux = 0, 0, Counter()
        for rank in range(WORLD):
            for expected, row in zip(plan["schedule"], jsonl(folder / f"rank_{rank}.jsonl"), strict=True):
                step = expected["step"]
                case = cases[expected["aux"][rank]]
                record = row["lexical"]
                expected_main = [(position, manifest[position]["id"], plan["expected_main_labels"][str(position)])
                                 for position in expected["main"][rank]]
                main = row["main"]
                rate = PEAK_LR * (0.5 if step in (1, STEPS) else 1.0)
                require(row["step"] == step and row["lr"] == rate and row["grad_norm"] > 0 and len(main) == ACCUM and
                        record == {"id": case["id"], "pcm_sha256": case["after_sha256"], "loss": record["loss"],
                                   "preferred_id": case["preferred_id"], "rejected_id": case["rejected_id"], "weight": weight} and
                        [(item["position"], item["id"], item["labels"]) for item in main] == expected_main and
                        all({field: item[field] for field in ("pcm_sha256", "target_sha256")} == primary[str(item["position"])] for item in main) and
                        all(isfinite(value) for value in (record["loss"], row["grad_norm"], *(item["loss"] for item in main))),
                        f"Budget or inputs differ in {arm} rank {rank} step {step}")
                if step == 1:
                    groups = ("speech_adapter", "lora")
                    isolated = row["isolated_lexical_gradients"]
                    require(row["frozen_unchanged"] and all(row["updates"][group]["changed_tensors"] > 0 and
                            row["gradients"][group]["max_parameter_grad_l2"] > 0 for group in groups) and
                            ((weight == 0 and isolated is None) or (weight > 0 and isolated is not None and
                             all(isolated[group]["max_parameter_grad_l2"] > 0 for group in groups))), "First step failed gradient isolation")
                    start = [record["loss"], *(item["loss"] for item in main)]
                    require(rank not in first_losses or max(abs(left - right) for left, right in zip(start, first_losses[rank], strict=True)) <= 1e-4,
                            "The arms did not start from matching scores")
                    first_losses[rank] = start
                labels += sum(item["labels"] for item in main)
                visits += len(main)
                aux[case["id"]] += 1
        require(labels == plan["main_labels_total"] and visits == STEPS * WORLD * ACCUM and sum(aux.values()) == STEPS * WORLD,
                f"Incorrect optimizer exposure for {arm}")
        totals[arm] = {"steps": STEPS, "main_visits": visits, "main_labels": labels, "lexical_visits": dict(aux),
                       "checkpoint_sha256": checksum}
    return totals


def replay_inputs(plan, manifest, cases):
    sys.path.insert(0, str(GUARDED))
    from evaluate_guarded import load_waits, probe_fresh

    sys.path.insert(0, str(RUNS / "en_zh_960ms_lexical_choice_admission_20261214_r1"))
    from admission import inputs as heldout_lexical

    words = heldout_lexical()
    facts, waits = probe_fresh.load(), load_waits(jsonl(WAIT_EVAL))
    held = {row["talk_id"] for row, _, _ in words}
    held.update(row["talk_id"] for row, _ in facts + [item for group in waits.values() for item in group])
    used = {case["talk_id"] for case in cases.values()}
    used.update(Path(manifest[position]["wav_path"]).stem for step in plan["schedule"] for rank in step["main"] for position in rank)
    require(len(held) == len(words) + len(facts) + sum(map(len, waits.values())) and not held & used,
            "Mechanism holdout overlaps train or contains duplicate talks")
    return words, facts, waits


def evaluate(output, words, facts, waits):
    from evaluate_guarded import REPLAY, load_checkpoint, persist, probe_fresh, replay_wait

    sys.path.insert(0, str(REPLAY))
    from replay import probe_draft

    sys.path.insert(0, str(RUNS / "en_zh_960ms_lexical_late_relations_20261214_r1"))
    from late_replay import observe_native, replay_late

    sys.modules.setdefault("bitsandbytes", None)
    import numpy as np
    import torch

    outcomes = {}
    for arm, checkpoint in {"anchor": ANCHOR, **{name: output / name / f"step_{RESULT_STEP}" for name in ARMS}}.items():
        model = load_checkpoint("npu:0", checkpoint)
        with torch.inference_mode():
            observed = []
            for row, initial, raw in words:
                audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                draft = replay_late(model, row, audio, lambda model, state, speech: observe_native(model, state, speech, torch))
                if arm == "anchor":
                    require(draft == initial, "Frozen anchor failed byte-identical word replay")
                observed.append({"id": row["id"], "talk_id": row["talk_id"], "pcm_sha256": row["after_sha256"],
                                 "review_class": row["review_class"], "after": draft})
            persist(output / f"{arm}_lexical.jsonl", observed)
            fact_results = [probe_fresh.replay(model, row, raw, torch, np, probe_draft) for row, raw in facts]
            persist(output / f"{arm}_facts.jsonl", fact_results)
            outcome = {"lexical": len(observed), "facts": len(fact_results), "waits": {},
                       "lexical_caps": sum(row["after"]["reason"] != "eos" for row in observed),
                       "fact_caps": sum(row[cut]["native"]["stop_reason"] != "eos"
                                        for row in fact_results for cut in ("earlier", "later"))}
            for scope, group in waits.items():
                results = [replay_wait(model, row, raw, probe_draft, np, torch) for row, raw in group]
                persist(output / f"{arm}_{scope}_waits.jsonl", results)
                outcome["waits"][scope] = {"drafts": len(results), "immediate_eos": sum(row["native"]["immediate_eos"] for row in results),
                                          "caps": sum(row["native"]["stop_reason"] != "eos" for row in results)}
        outcomes[arm] = outcome
        print("LEXICAL_TRIAL_REPLAY", arm, outcome, flush=True)
        del model
        gc.collect()
        torch.npu.empty_cache()
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    plan, manifest, cases, _ = load_plan(check_pcm=True)
    require(plan == json.loads((RUN / "PRIVATE_plan.json").read_bytes()), "Training plan drift")
    require(set(plan["expected_main_labels"]) == set(json.loads(PRIMARY_CONTRACT.read_bytes())), "Primary fingerprint coverage drift")
    words, facts, waits = replay_inputs(plan, manifest, cases)
    if args.output:
        training = audit_training(args.output, plan, manifest, cases)
        observed = evaluate(args.output, words, facts, waits)
        with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump({"training": training, "replay": observed, "scope": "mechanism only: semantic adjudication pending",
                       "confirm50_opened": False}, stream, indent=2, allow_nan=False)
    else:
        print("LEXICAL_TRIAL_PREFLIGHT_OK", len(cases), len(words), len(facts), sum(map(len, waits.values())))

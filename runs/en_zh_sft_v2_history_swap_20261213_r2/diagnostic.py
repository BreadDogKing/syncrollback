"""Intervene on actual committed token history, without changing Stage A decoding."""

from collections import Counter, defaultdict
import gc
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch


ARMS = ("base_v2", "step_1000")
SPLIT_COUNTS = {"sanity15": (15, 93), "holdout20": (20, 125)}
ACTION = (
    "turn_idx", "is_final_turn", "end_of_speech_prompt", "chunk_end_ms",
    "accepted_text", "accepted_tokens", "stop_reason", "immediate_eos_wait",
    "num_audio_frames_in_turn", "committed_audio_frames", "actual_resubmitted_old_frames",
    "external_rule_truncated",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_native(tokens, actual, expected, decode, fields=ACTION) -> None:
    require(len(tokens) == len(actual) == len(expected) > 0, "Incomplete native replay")
    for index, (ids, observed, saved) in enumerate(zip(tokens, actual, expected)):
        require(all(observed[key] == saved[key] for key in fields), f"Stage A action drift at {index}")
        require(len(ids) == saved["accepted_tokens"] and decode(ids) == saved["accepted_text"],
                f"Native committed tokens do not reproduce the audit at {index}")


def compare_histories(native: dict, swapped: dict) -> tuple[bool, str]:
    different = native["prior_ids"] != swapped["prior_ids"]
    if not different:
        require(all(native[key] == swapped[key] for key in ("stop", "margin", "winner")),
                "Decision drift under the same history")
    left = "stop" if native["stop"] else "write"
    right = "stop" if swapped["stop"] else "write"
    return different, f"{left}_to_{right}"


def dump(path: Path, payload) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def harvest(model, rows, waveforms, audits, stream):
    native = {}
    original = model.commit_turn
    for uid in rows:
        ids_by_round = []

        def capture_commit(state, adapted_speech_embeds, accepted_token_ids, **kwargs):
            ids_by_round.append(list(accepted_token_ids))
            return original(state, adapted_speech_embeds, accepted_token_ids, **kwargs)

        with patch.object(model, "commit_turn", new=capture_commit):
            instance, turns = stream(model, waveforms[uid], utt_id=uid, tgt_lang="zh", policy="no_retain",
                                     chunk_ms=960, max_new_tokens=48, enable_external_tail_truncation=False)
        audit_native(ids_by_round, turns, audits[uid]["turns"],
                     lambda ids: model.tokenizer.decode(ids, skip_special_tokens=True))
        require(instance["prediction"] == audits[uid]["prediction"], f"Stage A full output drift: {uid}")
        native[uid] = ids_by_round
    return native


def first_decision(model, state, speech, final: bool, torch) -> dict:
    captured = []

    def capture(_module, _args, logits):
        if not captured:
            captured.append(logits[0, -1].detach().float().cpu())

    hook = model.llm.get_output_embeddings().register_forward_hook(capture)
    try:
        draft = model.draft_turn(state, speech, max_new_tokens=1, is_final_turn=final)
    finally:
        hook.remove()
    logits, = captured
    stop_ids = sorted(model._stop_token_ids)
    winner = int(logits.argmax())
    stop = winner in stop_ids
    best_eos = float(logits[stop_ids].max())
    logits[stop_ids] = -torch.inf
    best_body = int(logits.argmax())
    best_body_logit = float(logits[best_body])
    require(stop == (draft.stop_reason.value == "eos") and draft.draft_token_ids == ([] if stop else [winner]),
            "First logit decision disagrees with live greedy decode")
    require(math.isfinite(best_eos) and math.isfinite(best_body_logit), "Non-finite action logit")
    return {"winner": winner, "stop": stop, "margin": best_eos - best_body_logit,
            "best_eos_logit": best_eos, "best_body_logit": best_body_logit,
            "best_body_token": best_body, "best_body_text": model.tokenizer.decode([best_body])}


def replay(model, arm, donors, rows, waveforms, audits, torch):
    output = []
    for uid, split in rows.items():
        waveform = waveforms[uid]
        states = {name: model.init_streaming_state("zh") for name in ARMS}
        start = 0
        turns = audits[uid]["turns"]
        for index, turn in enumerate(turns):
            end = min(start + 15360, len(waveform))
            final = end == len(waveform)
            require(end > start and end == round(turn["chunk_end_ms"] * 16)
                    and final == turn["end_of_speech_prompt"], f"Cutoff drift: {uid}/{index}")
            _, speech = model.encode_speech_with_raw_states(waveform[:end], end - start)
            frames = int(speech.shape[1])
            require(frames == turn["committed_audio_frames"], f"Frame drift: {uid}/{index}")
            paired = {}
            for name, state in states.items():
                history = donors[name][uid]
                result = first_decision(model, state, speech, final, torch)
                paired[name] = {**result, "prior_ids": history[:index]}
                model.commit_turn(state, speech, history[index], keep_audio_frames=frames, is_final_turn=final)
            require(paired[arm]["stop"] == turn["immediate_eos_wait"], f"Native first decision drift: {uid}/{index}")
            if donors[arm][uid][index]:
                require(paired[arm]["winner"] == donors[arm][uid][index][0], f"Native token drift: {uid}/{index}")
            other = next(name for name in ARMS if name != arm)
            different, transition = compare_histories(paired[arm], paired[other])
            output.append({"id": uid, "split": split, "turn": index + 1, "end_sample": end, "final": final,
                           "different_history": different, "transition": transition, "by_donor": paired})
            start = end
        require(start == len(waveform), f"Incomplete replay: {uid}")
    return output


def summarize(output):
    groups = defaultdict(Counter)
    for row in output:
        position = "final" if row["final"] else "nonfinal"
        history = "changed_history" if row["different_history"] else "identical_history"
        groups[f"{row['split']}/{position}/{history}"][row["transition"]] += 1
    return dict(groups)


def main(output: Path) -> None:
    sys.modules.setdefault("bitsandbytes", None)
    import torch
    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from proposed_modules.joint_sft_checkpoint import load_joint_sft_checkpoint
    from stage01.run_stage1_streaming import stream_single_utterance
    from stage01.train_probe import load_wav_segment

    root = Path.cwd()
    pilot = root / "runs/en_zh_960ms_pilot_20261211_r1"
    prior = root / "runs/en_zh_960ms_sft_v2_20261212_r3/npu_run"
    home = root.parent.parent
    stage_a = json.loads((prior / "stage_a.json").read_text(encoding="utf-8"))
    rows, waveforms = {}, {}
    audits = {arm: {} for arm in ARMS}
    for split, (row_count, turn_count) in SPLIT_COUNTS.items():
        with (pilot / f"{split}.jsonl").open(encoding="utf-8", newline="\n") as handle:
            records = [json.loads(line) for line in handle]
        ids = {row["id"] for row in records}
        require(len(ids) == len(records) == row_count and not (ids & rows.keys()), f"Invalid split: {split}")
        for arm in ARMS:
            values = stage_a["splits"][split]["arms"][arm]["per_utterance"]
            require(len(values) == row_count and {value["id"] for value in values} == ids
                    and sum(len(value["turns"]) for value in values) == turn_count, f"Invalid Stage A: {arm}/{split}")
            audits[arm].update((value["id"], value) for value in values)
        for row in records:
            uid = row["id"]
            rows[uid] = split
            waveforms[uid] = load_wav_segment(row["wav_path"], offset_sec=row["offset_sec"],
                                              duration_sec=row["duration_sec"])

    def new_base():
        return WhisperQwenSTModel.from_simulsense_dir(
            whisper_path=str(home / "models/whisper-large-v3"), qwen_path=str(home / "models/Qwen3-8B"),
            simulsense_dir=str(root / "assets/models/SimulSense/translation/en-zh"), device="npu:0",
            streaming_prompt_mode="standard", whisper_left_context_ms=15000,
            whisper_do_normalize=True, whisper_padding_mask=False, explicit_end_of_speech=True,
        )

    model = new_base()
    donors = {ARMS[0]: harvest(model, rows, waveforms, audits[ARMS[0]], stream_single_utterance)}
    dump(output / "base_v2_native_ids.json", donors[ARMS[0]])
    print("NATIVE_HISTORY_MATCH base_v2", flush=True)
    load_joint_sft_checkpoint(model, prior / "train/step_1000")
    donors[ARMS[1]] = harvest(model, rows, waveforms, audits[ARMS[1]], stream_single_utterance)
    dump(output / "step_1000_native_ids.json", donors[ARMS[1]])
    print("NATIVE_HISTORY_MATCH step_1000", flush=True)

    summary = {}
    for arm in reversed(ARMS):
        if arm == ARMS[0]:
            del model
            gc.collect()
            torch.npu.empty_cache()
            model = new_base()
        with torch.inference_mode():
            matched = replay(model, arm, donors, rows, waveforms, audits[arm], torch)
        expected_turns = sum(turns for _, turns in SPLIT_COUNTS.values())
        require(len(matched) == expected_turns, f"Wrong replay coverage: {arm}")
        dump(output / f"{arm}_paired.json", matched)
        summary[arm] = summarize(matched)
        print("HISTORY_SWAP_MATCH", arm, len(matched), flush=True)
    dump(output / "summary.json", {"utterances": len(rows), "paired_turns_per_arm": expected_turns,
                                   "confirm50_opened": False, "groups": summary})
    print("HISTORY_SWAP_COMPLETE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Frozen Stage A replays for compute overhead and empty-history EOS diagnosis."""

import json
from pathlib import Path
from statistics import mean
import sys

sys.modules.setdefault("bitsandbytes", None)

import torch

from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.joint_sft_checkpoint import load_joint_sft_checkpoint
from stage01.run_stage1_streaming import stream_single_utterance
from stage01.train_probe import load_wav_segment


IDS = ("ted_779_98", "ted_767_186", "ted_790_138", "ted_779_70")
EMPTY_ID = IDS[0]
ACTION = ("turn_idx", "is_final_turn", "end_of_speech_prompt", "chunk_end_ms",
          "accepted_text", "accepted_tokens", "stop_reason", "immediate_eos_wait")


def dump(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def action_key(audits):
    return [tuple(turn[field] for field in ACTION) for turn in audits]


def decode(model, waveforms):
    output = {}
    for sample_id, waveform in waveforms.items():
        instance, audits = stream_single_utterance(
            model, waveform, utt_id=sample_id, tgt_lang="zh", policy="no_retain",
            chunk_ms=960, max_new_tokens=48, enable_external_tail_truncation=False,
        )
        output[sample_id] = {"prediction": instance["prediction"], "turns": audits}
    return output


def eos_margin(model, waveform):
    state = model.init_streaming_state("zh")
    out = []
    start = 0
    while start < len(waveform):
        end = min(start + 15360, len(waveform))
        _, speech = model.encode_speech_with_raw_states(waveform[:end], end - start)
        final = end == len(waveform)
        for marker in ((True, False) if final else (False,)):
            captured = []

            def capture(_module, _args, logits):
                if not captured:
                    captured.append(logits[0, -1].float().detach().cpu())

            hook = model.llm.get_output_embeddings().register_forward_hook(capture)
            try:
                draft = model.draft_turn(state, speech, max_new_tokens=1, is_final_turn=marker)
            finally:
                hook.remove()
            logits = captured[0]
            stop_ids = sorted(model._stop_token_ids)
            best_eos = max(float(logits[token]) for token in stop_ids)
            best_token = int(logits.argmax())
            assert (best_token in stop_ids) == (not draft.draft_token_ids)
            alternative_logits = logits.clone()
            alternative_logits[stop_ids] = -torch.inf
            best_body = int(alternative_logits.argmax())
            out.append({"cutoff_samples": end, "end_marker": marker, "winner": best_token,
                        "eos_logit": best_eos, "best_nonstop_logit": float(logits[best_body]),
                        "eos_minus_nonstop": best_eos - float(logits[best_body]),
                        "best_nonstop_text": model.tokenizer.decode([best_body]),
                        "actual_history": ""})
        model.commit_turn(state, speech, [], keep_audio_frames=int(speech.shape[1]), is_final_turn=final)
        start = end
    return out


def main(output):
    root = Path.cwd()
    pilot = root / "runs/en_zh_960ms_pilot_20261211_r1"
    prior = root / "runs/en_zh_960ms_sft_v2_20261212_r3/npu_run"
    home = root.parent.parent
    records = {}
    for split in ("sanity15", "holdout20"):
        with (pilot / f"{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["id"] in IDS:
                    assert row["id"] not in records
                    records[row["id"]] = row
    waveforms = {sample_id: load_wav_segment(
        records[sample_id]["wav_path"], offset_sec=records[sample_id]["offset_sec"],
        duration_sec=records[sample_id]["duration_sec"],
    ) for sample_id in IDS}
    expected = json.loads((prior / "stage_a.json").read_text(encoding="utf-8"))
    model = WhisperQwenSTModel.from_simulsense_dir(
        whisper_path=str(home / "models/whisper-large-v3"), qwen_path=str(home / "models/Qwen3-8B"),
        simulsense_dir=str(root / "assets/models/SimulSense/translation/en-zh"), device="npu:0",
        streaming_prompt_mode="standard", whisper_left_context_ms=15000,
        whisper_do_normalize=True, whisper_padding_mask=False, explicit_end_of_speech=True,
    )
    timings, comparisons, paired = {}, {}, {}
    for arm in ("base_v2", "step_1000", "step_1000_merged"):
        if arm == "step_1000":
            load_joint_sft_checkpoint(model, prior / "train/step_1000")
        elif arm == "step_1000_merged":
            model.llm = model.llm.merge_and_unload(safe_merge=True).eval()
        decode(model, {EMPTY_ID: waveforms[EMPTY_ID]})
        repeats = [decode(model, waveforms) for _ in range(2)]
        dump(output / f"{arm}_decode.json", repeats)
        if arm != "step_1000_merged":
            paired[arm] = eos_margin(model, waveforms[EMPTY_ID])
            dump(output / f"{arm}_eos.json", paired[arm])
        ref = {row["id"]: row["turns"] for split in expected["splits"].values()
               for row in split["arms"]["base_v2" if arm == "base_v2" else "step_1000"]["per_utterance"]}
        comparisons[arm] = {sample_id: [action_key(run[sample_id]["turns"]) == action_key(ref[sample_id])
                                        for run in repeats] for sample_id in IDS}
        timings[arm] = [mean(turn["turn_compute_ms"] for row in run.values() for turn in row["turns"])
                        for run in repeats]
        print("ROOTCAUSE_ARM", arm, timings[arm], comparisons[arm], flush=True)
    unmerged = json.loads((output / "step_1000_decode.json").read_text(encoding="utf-8"))
    merged = json.loads((output / "step_1000_merged_decode.json").read_text(encoding="utf-8"))
    same_actions = {sample_id: [action_key(left[sample_id]["turns"]) == action_key(right[sample_id]["turns"])
                                for left, right in zip(unmerged, merged)] for sample_id in IDS}
    dump(output / "summary.json", {"sample_ids": IDS, "paired_actions_equal": same_actions,
                                  "stage_a_actions_equal": comparisons, "mean_turn_compute_ms": timings,
                                  "episode_eos": paired, "confirm50_opened": False})
    print("ROOTCAUSE_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

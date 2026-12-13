"""Measure last-logit-only inference for a frozen 960 ms checkpoint."""

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch


IDS = ("ted_779_98", "ted_767_186", "ted_790_138", "ted_779_70")
ACTION = ("chunk_end_ms", "is_final_turn", "end_of_speech_prompt", "accepted_text",
          "accepted_tokens", "stop_reason", "immediate_eos_wait", "committed_audio_frames")


@contextmanager
def last_logit_only(llm):
    original = llm.forward

    def forward(*args, **kwargs):
        if "logits_to_keep" in kwargs:
            raise RuntimeError("Unexpected explicit projection scope in native inference")
        return original(*args, **kwargs, logits_to_keep=1)

    with patch.object(llm, "forward", new=forward):
        yield


def dump(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def decode(model, waveforms, stream):
    data = {}
    original = model.commit_turn
    for uid, waveform in waveforms.items():
        tokens = []

        def commit(state, adapted_speech_embeds, accepted_token_ids, **kwargs):
            tokens.append(list(accepted_token_ids))
            return original(state, adapted_speech_embeds, accepted_token_ids, **kwargs)

        with patch.object(model, "commit_turn", new=commit):
            instance, audits = stream(model, waveform, utt_id=uid, tgt_lang="zh", policy="no_retain",
                                      chunk_ms=960, max_new_tokens=48, enable_external_tail_truncation=False)
        if len(tokens) != len(audits) or len(audits) != (len(waveform) + 15359) // 15360:
            raise RuntimeError(f"Incomplete turn coverage: {uid}")
        data[uid] = {"prediction": instance["prediction"], "committed_token_ids": tokens, "audits": audits}
    return data


def actions(audits):
    return [tuple(turn[key] for key in ACTION) for turn in audits]


def main(out):
    sys.modules.setdefault("bitsandbytes", None)
    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from stage01.run_stage1_streaming import stream_single_utterance
    from stage01.train_probe import load_wav_segment

    project = Path.cwd()
    home = project.parent.parent
    pilot = project / "runs/en_zh_960ms_pilot_20261211_r1"
    prior = project / "runs/en_zh_960ms_sft_v2_20261212_r3/npu_run"
    stage_a = json.loads((prior / "stage_a.json").read_bytes())
    reference = {row["id"]: row for split in stage_a["splits"].values()
                 for row in split["arms"]["step_1000"]["per_utterance"]}
    records = {}
    for split in ("sanity15", "holdout20"):
        with (pilot / f"{split}.jsonl").open(encoding="utf-8", newline="\n") as handle:
            records.update((row["id"], row) for line in handle if (row := json.loads(line))["id"] in IDS)
    waveforms = {uid: load_wav_segment(records[uid]["wav_path"], offset_sec=records[uid]["offset_sec"],
                                       duration_sec=records[uid]["duration_sec"]) for uid in IDS}
    model = WhisperQwenSTModel.from_simulsense_dir(
        whisper_path=str(home / "models/whisper-large-v3"), qwen_path=str(home / "models/Qwen3-8B"),
        simulsense_dir=str(project / "assets/models/SimulSense/translation/en-zh"), device="npu:0",
        streaming_prompt_mode="standard", whisper_left_context_ms=15000, whisper_do_normalize=True,
        whisper_padding_mask=False, explicit_end_of_speech=True,
        joint_sft_checkpoint=str(prior / "train/step_1000"),
    )

    def run(mode, waves):
        with last_logit_only(model.llm) if mode == "last" else nullcontext():
            return decode(model, waves, stream_single_utterance)

    for mode in ("native", "last"):
        run(mode, {IDS[0]: waveforms[IDS[0]]})
    trials = []
    for index, mode in enumerate(("native", "last", "last", "native"), 1):
        payload = run(mode, waveforms)
        dump(out / f"{index}_{mode}.json", payload)
        trials.append((mode, payload))
        print("LAST_LOGIT_TRIAL", index, mode, flush=True)

    exact = {}
    stage_a_native = {}
    for uid in IDS:
        first = trials[0][1][uid]
        exact[uid] = all((row["committed_token_ids"], row["prediction"], actions(row["audits"])) == (
            first["committed_token_ids"], first["prediction"], actions(first["audits"]))
            for _, trial in trials for row in (trial[uid],))
        stage_a_native[uid] = all(actions(trial[uid]["audits"]) == actions(reference[uid]["turns"])
                                  for mode, trial in trials if mode == "native")
    metric_samples = {}
    for mode in ("native", "last"):
        metric_samples[mode] = [mean(turn["turn_compute_ms"] for uid in IDS if exact[uid]
                                     for turn in payload[uid]["audits"])
                                for name, payload in trials if name == mode] if any(exact.values()) else []
    result = {"ids": IDS, "exact_tokens_and_actions": exact, "native_matches_stage_a": stage_a_native,
              "turn_compute_ms_replicates_on_exact_cases_only": metric_samples,
              "all_cases_exact": all(exact.values()), "confirm50_opened": False}
    dump(out / "summary.json", result)
    print("LAST_LOGIT_BENCH_COMPLETE", result, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

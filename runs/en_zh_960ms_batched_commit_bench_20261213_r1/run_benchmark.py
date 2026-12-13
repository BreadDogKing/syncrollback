"""Compare separate and concatenated cache commits on two frozen weight sets."""

from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

sys.modules.setdefault("bitsandbytes", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "en_zh_960ms_last_logit_bench_20261213_r1"))
from benchmark import IDS, actions, decode, dump
from batched_commit import commit
from proposed_modules.backbone_simulsense import WhisperQwenSTModel
from proposed_modules.joint_sft_checkpoint import load_joint_sft_checkpoint
from stage01.run_stage1_streaming import stream_single_utterance
from stage01.train_probe import load_wav_segment


def main(output):
    root = Path.cwd()
    pilot = root / "runs/en_zh_960ms_pilot_20261211_r1"
    prior = root / "runs/en_zh_960ms_sft_v2_20261212_r3/npu_run"
    recorded = json.loads((prior / "stage_a.json").read_bytes())
    home = root.parent.parent
    records = {}
    for split in ("sanity15", "holdout20"):
        with (pilot / f"{split}.jsonl").open(encoding="utf-8", newline="\n") as handle:
            records.update((row["id"], row) for line in handle if (row := json.loads(line))["id"] in IDS)
    waves = {uid: load_wav_segment(records[uid]["wav_path"], offset_sec=records[uid]["offset_sec"],
                                   duration_sec=records[uid]["duration_sec"]) for uid in IDS}
    model = WhisperQwenSTModel.from_simulsense_dir(
        whisper_path=str(home / "models/whisper-large-v3"), qwen_path=str(home / "models/Qwen3-8B"),
        simulsense_dir=str(root / "assets/models/SimulSense/translation/en-zh"), device="npu:0",
        streaming_prompt_mode="standard", whisper_left_context_ms=15000,
        whisper_do_normalize=True, whisper_padding_mask=False, explicit_end_of_speech=True,
    )

    def sample(mode, inputs):
        scope = patch.object(model, "commit_turn", new=partial(commit, model)) if mode == "batched" else nullcontext()
        with scope:
            return decode(model, inputs, stream_single_utterance)

    verdict = {}
    for arm in ("base_v2", "step_1000"):
        if arm == "step_1000":
            load_joint_sft_checkpoint(model, prior / "train/step_1000")
        baseline = {row["id"]: row["turns"] for split in recorded["splits"].values()
                    for row in split["arms"][arm]["per_utterance"]}
        for mode in ("native", "batched"):
            sample(mode, {IDS[0]: waves[IDS[0]]})
        trials = []
        for index, mode in enumerate(("native", "batched", "batched", "native"), 1):
            payload = sample(mode, waves)
            dump(output / f"{arm}_{index}_{mode}.json", payload)
            trials.append((mode, payload))
            print("BATCHED_COMMIT_TRIAL", arm, index, mode, flush=True)

        signature = lambda row: (row["committed_token_ids"], row["prediction"], actions(row["audits"]))
        exact = {uid: all(signature(trial[uid]) == signature(trials[0][1][uid]) for _, trial in trials) for uid in IDS}
        original = {uid: all(actions(trial[uid]["audits"]) == actions(baseline[uid])
                             for mode, trial in trials if mode == "native") for uid in IDS}
        all_repeats = {mode: [mean(turn["turn_compute_ms"] for uid in IDS if exact[uid] for turn in trial[uid]["audits"])
                              for name, trial in trials if name == mode] if any(exact.values()) else []
                       for mode in ("native", "batched")}
        verdict[arm] = {"committed_tokens_and_actions_exact": exact, "native_matches_stage_a": original,
                        "turn_compute_ms_on_exact_cases_only": all_repeats}
    dump(output / "summary.json", {"comparison": verdict, "confirm50_opened": False})
    print("BATCHED_COMMIT_COMPLETE", verdict, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

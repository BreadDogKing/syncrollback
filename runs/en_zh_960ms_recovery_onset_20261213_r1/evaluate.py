"""Evaluate fixed onset pairs on named joint checkpoints without training or confirmation."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import wave


RUN = Path(__file__).resolve().parent
ROOT = RUN.parent.parent
REPLAY = RUN.parent / "en_zh_960ms_sft_recovery_pairs_20261213_r1"
REFERENCE = RUN.parent / "en_zh_sft_v2_history_swap_20261213_r2"
ANCHOR = RUN.parent / "en_zh_960ms_sft_v2_20261212_r3/npu_run/train/step_1000"
QUIET = RUN.parent / "en_zh_960ms_recovery_train_20261213_r1/npu_run/recovery/step_32"


def load_cases():
    raw = (RUN / "PRIVATE_onset_eval_pairs.jsonl").read_bytes()
    audit = json.loads((RUN / "eval_audit.json").read_bytes())
    if sha256(raw).hexdigest() != audit["pairs_sha256"] or audit["confirm50_opened"] is not False:
        raise ValueError("Onset replay cohort SHA mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != len({row["talk_id"] for row in rows}) or len(rows) != 24:
        raise ValueError("Expected 24 distinct talks")
    cases = []
    for row in rows:
        index = row["current_turn_index"]
        assert row["cutoff_samples"] == (index + 1) * 15360 and row["natural_end"] is False
        assert row["withheld_history"] == row["complete_history"][:-1] + [""]
        assert row["complete_history"][-1] == row["recovery_span_zh"]
        with wave.open(row["wav_path"], "rb") as source:
            assert (source.getframerate(), source.getnchannels(), source.getsampwidth()) == (16000, 1, 2)
            source.setpos(row["start_sample"])
            pcm = source.readframes(row["cutoff_samples"])
        assert len(pcm) == 2 * row["cutoff_samples"] and sha256(pcm).hexdigest() == row["prefix_pcm_sha256"]
        cases.append(({**row, "true_final": False, "cut_sample": row["cutoff_samples"],
                       "withheld_zh": row["recovery_span_zh"],
                       "prior_turn_end_samples": [15360 * (turn + 1) for turn in range(index)]}, pcm))
    return audit, cases


def main(output, arms):
    sys.modules.setdefault("bitsandbytes", None)
    sys.path[:0] = [str(REPLAY), str(REFERENCE)]
    from diagnostic import dump, first_decision
    from replay import replay, summarize
    import numpy
    import torch
    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from proposed_modules.joint_sft_checkpoint import PROTOCOL, sha256 as file_sha256

    audit, cases = load_cases()
    summary = {}
    for name in arms:
        checkpoint = {"anchor": ANCHOR, "quiet": QUIET}.get(name, output / name / "step_32")
        model = WhisperQwenSTModel.from_simulsense_dir(
            **PROTOCOL, device="npu:0", whisper_path=str(ROOT.parent.parent / "models/whisper-large-v3"),
            qwen_path=str(ROOT.parent.parent / "models/Qwen3-8B"),
            simulsense_dir=str(ROOT / "assets/models/SimulSense/translation/en-zh"),
            joint_sft_checkpoint=str(checkpoint),
        )
        with torch.inference_mode():
            rows = [{**replay(model, pair, pcm, first_decision, torch, numpy),
                     "expected_current": pair["complete_target_zh"], "expected_recovered_and_current": pair["withheld_target_zh"]}
                    for pair, pcm in cases]
        del model
        torch.npu.empty_cache()
        dump(output / f"{name}_onset.json", rows)
        summary[name] = {"checkpoint_sha256": file_sha256(checkpoint / "checkpoint.json"), "strata": {
            group: summarize([row for row in rows if bool(row["expected_current"]) == expected])
            for group, expected in (("wait", False), ("write", True))}}
        print("ONSET_MECHANISM_COMPLETE", name, len(rows), flush=True)
    dump(output / f"onset_{'_'.join(arms)}.json", {"arms": summary, "pairs_sha256": audit["pairs_sha256"],
                                                "confirm50_opened": False})


if __name__ == "__main__":
    if sys.argv[1:] == ["--validate"]:
        audit, cases = load_cases()
        print("ONSET_EVAL_PREFIXES_OK", len(cases), audit["pairs_sha256"])
    else:
        main(Path(sys.argv[1]), sys.argv[2:])

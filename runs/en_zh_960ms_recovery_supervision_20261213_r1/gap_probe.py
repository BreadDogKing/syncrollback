"""Check whether the old candidate already recovers at quiet native gaps."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import wave


RUN = Path(__file__).resolve().parent


def load_rows():
    audit = json.loads((RUN / "audit.json").read_bytes())
    manifest = (RUN / "PRIVATE_train_gap_pairs.jsonl").read_bytes()
    assert sha256(manifest).hexdigest() == audit["pair_sha256"] and audit["confirm50_read"] is False
    selected = [json.loads(line) for line in manifest.splitlines()[:24]]
    assert len(selected) == len({row["talk_id"] for row in selected}) == 24
    inputs = []
    for row in selected:
        index = row["current_turn_index"]
        assert row["cutoff_samples"] == 15360 * (index + 1)
        assert row["natural_end"] is False and row["complete_target_zh"] == "" and row["current_turn_rms_dbfs"] <= -40
        assert row["withheld_history"] == row["complete_history"][:-1] + [""]
        assert row["complete_history"][-1] == row["withheld_target_zh"] and len(row["complete_history"]) == index
        with wave.open(row["wav_path"], "rb") as audio:
            assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
            audio.setpos(row["start_sample"])
            pcm = audio.readframes(row["cutoff_samples"])
        assert len(pcm) == 2 * row["cutoff_samples"] and sha256(pcm).hexdigest() == row["prefix_pcm_sha256"]
        inputs.append(({**row, "true_final": False, "cut_sample": row["cutoff_samples"],
                        "prior_turn_end_samples": [15360 * (turn + 1) for turn in range(index)],
                        "withheld_zh": row["withheld_target_zh"]}, pcm))
    return audit, inputs


def main():
    audit, inputs = load_rows()
    if sys.argv[1:] == ["--verify-input"]:
        print("GAP_INPUT_VERIFIED", len(inputs), audit["pair_sha256"])
        return
    output = Path(sys.argv[1])
    sys.modules.setdefault("bitsandbytes", None)
    for name in ("en_zh_sft_v2_history_swap_20261213_r2", "en_zh_960ms_sft_recovery_pairs_20261213_r1"):
        sys.path.insert(0, str(RUN.parent / name))
    from diagnostic import dump, first_decision
    from replay import replay, summarize
    import numpy
    import torch
    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from proposed_modules.joint_sft_checkpoint import load_joint_sft_checkpoint

    root = RUN.parent.parent
    home = root.parent.parent
    checkpoint = RUN.parent / "en_zh_960ms_sft_v2_20261212_r3/npu_run/train/step_1000"
    model = WhisperQwenSTModel.from_simulsense_dir(
        whisper_path=str(home / "models/whisper-large-v3"), qwen_path=str(home / "models/Qwen3-8B"),
        simulsense_dir=str(root / "assets/models/SimulSense/translation/en-zh"), device="npu:0",
        streaming_prompt_mode="standard", whisper_left_context_ms=15000,
        whisper_do_normalize=True, whisper_padding_mask=False, explicit_end_of_speech=True,
    )
    load_joint_sft_checkpoint(model, checkpoint)
    with torch.inference_mode():
        rows = [replay(model, pair, pcm, first_decision, torch, numpy) for pair, pcm in inputs]
    dump(output / "step_1000.json", rows)
    stats = summarize(rows)
    dump(output / "summary.json", {"stats": stats, "manifest_sha256": audit["pair_sha256"],
                                   "checkpoint": str(checkpoint), "confirm50_opened": False})
    print("GAP_PROBE_COMPLETE", dict(stats), flush=True)


if __name__ == "__main__":
    main()

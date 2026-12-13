"""Measure the response to withholding a previously released translation span."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import wave


RUN = Path(__file__).resolve().parent
HISTORY_AUDIT = RUN.parent / "en_zh_sft_v2_history_swap_20261213_r2"


def load_cohort():
    audit = json.loads((RUN / "audit.json").read_bytes())
    frozen = (RUN / "PRIVATE_pairs.jsonl").read_bytes()
    assert sha256(frozen).hexdigest() == audit["pairs_sha256"]
    assert audit["confirm50_read"] is False and audit["forbidden_for_short_window_holdout"] is True
    pairs = [json.loads(line) for line in frozen.splitlines()]
    assert len(pairs) == len({row["talk_id"] for row in pairs}) == 21
    assert sum(row["true_final"] for row in pairs) == 6
    audio = {}
    for row in pairs:
        complete = row["complete_history"]
        assert row["withheld_history"] == [*complete[:-1], ""] and complete[-1] == row["withheld_zh"]
        turn = row["turn_index"]
        assert 1 <= turn <= 4 and len(complete) == turn
        assert row["latest_aligned_target_anchor_sample"] <= row["prior_turn_cut_abs"]
        assert row["prior_turn_end_samples"] == [15360 * (index + 1) for index in range(turn)]
        assert row["prior_turn_cut_abs"] == row["start_sample"] + row["prior_turn_end_samples"][-1]
        tail = row["cut_sample"] - row["prior_turn_end_samples"][-1]
        assert 0 < tail <= 15360 and (row["true_final"] or tail == 15360)
        with wave.open(row["wav_path"], "rb") as stream:
            assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (16000, 1, 2)
            stream.setpos(row["start_sample"])
            pcm = stream.readframes(row["cut_sample"])
        assert len(pcm) == 2 * row["cut_sample"] and sha256(pcm).hexdigest() == row["prefix_pcm_sha256"]
        audio[row["id"]] = pcm
    return audit, pairs, audio


def replay(model, pair, pcm, first_decision, torch, numpy):
    wav = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768.0
    states = {history: model.init_streaming_state("zh") for history in ("complete", "withheld")}
    start = 0
    for index, end in enumerate(pair["prior_turn_end_samples"]):
        _, speech = model.encode_speech_with_raw_states(wav[:end], end - start)
        for history, state in states.items():
            text = pair[f"{history}_history"][index]
            tokens = model.tokenizer.encode(text, add_special_tokens=False)
            model.commit_turn(state, speech, tokens, keep_audio_frames=int(speech.shape[1]), is_final_turn=False)
        start = end
    _, speech = model.encode_speech_with_raw_states(wav, len(wav) - start)
    expected = model.tokenizer.encode(pair["withheld_zh"], add_special_tokens=False)
    assert expected and len(expected) < 48
    assert states["complete"].committed_token_ids == [*states["withheld"].committed_token_ids, *expected]
    result = {"id": pair["id"], "true_final": pair["true_final"], "cut_sample": pair["cut_sample"],
              "withheld_zh": pair["withheld_zh"], "expected_token_ids": expected}
    for history, state in states.items():
        decision = first_decision(model, state, speech, pair["true_final"], torch)
        draft = model.draft_turn(state, speech, max_new_tokens=48, is_final_turn=pair["true_final"])
        drafted = draft.draft_token_ids
        assert decision["stop"] == (not drafted and draft.stop_reason.value == "eos")
        assert not drafted or drafted[0] == decision["winner"]
        result[history] = {**decision, "text": model.tokenizer.decode(drafted, skip_special_tokens=True),
                           "ids": drafted, "stop_reason": draft.stop_reason.value,
                           "begins_with_reference_span": drafted[:len(expected)] == expected}
    return result


def summarize(rows):
    groups = defaultdict(Counter)
    for row in rows:
        stats = groups["final" if row["true_final"] else "nonfinal"]
        stats["cases"] += 1
        for condition in ("complete", "withheld"):
            stats[f"{condition}_eos"] += row[condition]["stop"]
            stats[f"{condition}_starts_with_span"] += row[condition]["begins_with_reference_span"]
        stats["stop_to_write"] += row["complete"]["stop"] and not row["withheld"]["stop"]
        stats["stop_to_reference_span"] += row["complete"]["stop"] and row["withheld"]["begins_with_reference_span"]
    return groups


def main():
    audit, pairs, audio = load_cohort()
    if sys.argv[1:] == ["--verify-input"]:
        print("RECOVERY_INPUTS_VERIFIED", len(pairs), audit["pairs_sha256"])
        return
    output = Path(sys.argv[1])
    sys.modules.setdefault("bitsandbytes", None)
    sys.path.insert(0, str(HISTORY_AUDIT))
    from diagnostic import dump, first_decision
    import numpy
    import torch
    from proposed_modules.backbone_simulsense import WhisperQwenSTModel
    from proposed_modules.joint_sft_checkpoint import load_joint_sft_checkpoint

    root = RUN.parent.parent
    home = root.parent.parent
    prior = RUN.parent / "en_zh_960ms_sft_v2_20261212_r3/npu_run/train/step_1000"
    model = WhisperQwenSTModel.from_simulsense_dir(
        whisper_path=str(home / "models/whisper-large-v3"), qwen_path=str(home / "models/Qwen3-8B"),
        simulsense_dir=str(root / "assets/models/SimulSense/translation/en-zh"), device="npu:0",
        streaming_prompt_mode="standard", whisper_left_context_ms=15000,
        whisper_do_normalize=True, whisper_padding_mask=False, explicit_end_of_speech=True,
    )
    summary = {}
    for arm in ("base_v2", "step_1000"):
        if arm == "step_1000":
            load_joint_sft_checkpoint(model, prior)
        with torch.inference_mode():
            rows = [replay(model, pair, audio[pair["id"]], first_decision, torch, numpy) for pair in pairs]
        summary[arm] = summarize(rows)
        dump(output / f"{arm}.json", rows)
        print("RECOVERY_ARM_COMPLETE", arm, len(rows), dict(summary[arm]), flush=True)
    dump(output / "summary.json", {"arms": summary, "audit_sha256": sha256((RUN / "audit.json").read_bytes()).hexdigest(),
                                  "confirm50_opened": False})


if __name__ == "__main__":
    main()

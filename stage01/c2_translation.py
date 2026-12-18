"""Matched free decoding on a frozen sample clock. Times and ordinals are zero-based."""
from __future__ import annotations

from stage01.causal_boundaries import CAP, CHUNK, FRAME, fixed_quota, reference_cut
from stage01.evaluate_stage1 import physical_word_observations


def source_targets(record: dict) -> list[dict]:
    """Keep one target per source ordinal, retaining every later cut for sensitivity."""
    words = {}
    expected = list(range(CHUNK, record["samples"], CHUNK))
    if [r["cut"] for r in record["cuts"]] != expected:
        raise ValueError("Missing physical cut")
    for i, ref in enumerate(record["cuts"]):
        t = ref["cut"]
        if ref != dict(cut=t, **reference_cut(record["word_intervals"], t)):
            raise ValueError("Source grid changed")
        if ref["category"] != "word":
            continue
        word = ref["index"]
        if ref["end"] > record["samples"]:
            raise ValueError("Incomplete word")
        if word in words:
            words[word]["later"].append(i)
            continue
        onset, offset = t - ref["start"] <= FRAME, ref["end"] - t <= FRAME
        edge = ("both" if onset and offset else "near_onset" if onset else
                "near_offset" if offset else "strict")
        complete = (ref["end"] - 1) // CHUNK
        words[word] = dict(word=word, first=i, complete=complete, observe=max(i+1, complete),
                           edge=edge, required=ref["required"], duration=ref["end"]-ref["start"],
                           later=[])
    return list(words.values())


def audit_translation(record: dict, turns: list[dict], arm: str, quotas=None) -> dict:
    """Validate actual frame receipts and accepted drafts before constructing quotas."""
    ledger = physical_word_observations(record, turns)
    policy = {"c2":"probe_only", "mfa":"mfa_word_holdback", "zero":"no_retain",
              "fixed":"fixed_holdback", "fixed_mfa":"fixed_holdback",
              "repeat":"repeated_input_c2", "tight":"probe_only", "fixed_tight":"fixed_holdback",
              "pre_decode_c2":"pre_decode_c2", "pre_decode_fixed":"pre_decode_fixed",
              "pre_decode_mfa":"pre_decode_mfa"}[arm]
    if policy in {"fixed_holdback", "pre_decode_fixed"} and (quotas is None or len(quotas) != len(ledger["cuts"])):
        raise ValueError("Unscheduled fixed arm")
    for i, turn in enumerate(turns):
        s = turn.get("encoder_valid_frames", turn["num_audio_frames_in_turn"])
        draft = turn.get("llm_draft_frames", s)
        r = turn["planned_retain_frames"]
        origin = max(0, turn["raw_slice_start_sample"] - 240000)
        start = turn["raw_slice_start_sample"] - origin
        n = max(1, round((turn["end_sample"] - origin) / FRAME) - start // FRAME)
        if (turn["policy"] != policy or turn["encoder_start_sample"] != origin
                or turn["whisper_left_context"] != start or s != n or draft < turn["actual_resubmitted_old_frames"]
                or (arm.startswith("pre_decode_") and (
                    turn["llm_draft_start_sample"] != turn["raw_slice_start_sample"]
                    or turn["llm_draft_end_sample"] != turn["raw_slice_start_sample"] + draft * FRAME))
                or turn["rounding_samples"] != origin + start + s*FRAME - turn["end_sample"]
                or turn["is_final_turn"] != turn["end_of_speech_prompt"]
                or turn["committed_audio_frames"] != (s if arm == "repeat" else s-r) or not 0 <= r <= min(CAP,s)
                or turn["raw_draft_ids"] != turn["accepted_ids"] or turn["external_rule_truncated"]
                or turn["immediate_eos_wait"] != (not turn["raw_draft_ids"] and turn["stop_reason"] == "eos")):
            raise ValueError("Invalid free-decoding trajectory")
        if turn["is_final_turn"]:
            continue
        if arm in {"c2", "repeat", "tight", "pre_decode_c2"}:
            # Frozen C2 ledgers predate the explicit trigger field.
            trigger = turn["selection"].get("trigger", 0.5 if arm == "c2" else None)
            if trigger != (0.99 if arm == "tight" else 0.5):
                raise ValueError("Unexpected probe threshold")
            expected = turn["selection"]["planned"]
        elif arm in {"mfa", "pre_decode_mfa"}:
            expected = min(CAP, ledger["cuts"][i]["required"])
        else:
            expected = 0 if arm == "zero" else quotas[i]
        if r != expected:
            raise ValueError("Incorrect physical quota")
    return ledger


def fixed_schedule(records: list[dict], totals: dict[str, int]) -> dict[str, list[int]]:
    """Allocate a single cohort by manifest order, independent of worker order."""
    ids = [x["id"] for x in records]
    if (not records or len({x["group"] for x in records}) != 1 or len(set(ids)) != len(ids)
            or set(ids) != totals.keys()):
        raise ValueError("Cohort mismatch")
    n = sum(len(x["cuts"]) for x in records)
    total = sum(totals.values())
    result = {}
    pos = 0
    for row in records:
        k = len(row["cuts"])
        value = totals[row["id"]]
        if type(value) is not int or not 0 <= value <= CAP*k:
            raise ValueError("Invalid receipt")
        result[row["id"]] = [fixed_quota(i, total, n) for i in range(pos, pos+k)]
        pos += k
    return result

def audit_repeated_pair(record: dict, delayed: list[dict], repeated: list[dict]) -> int:
    """Check physical equivalence before interpreting delayed vs repeated commits."""
    base = audit_translation(record, delayed, "c2")
    other = audit_translation(record, repeated, "repeat")
    keys = ("turn_idx", "end_sample", "encoder_start_sample", "raw_start_frame", "raw_end_frame",
            "received_start_sample", "new_start_sample", "raw_slice_start_sample", "llm_old_end_sample",
            "carried_samples", "planned_retain_frames", "actual_resubmitted_old_frames", "adapted_valid_frames")
    for i, (a, b) in enumerate(zip(delayed, repeated, strict=True)):
        for key in keys:
            if a[key] != b[key]:
                raise ValueError(f"Acoustic plan differs at {record['id']} turn {i}, field {key}")
    extra = sum(b["committed_audio_frames"] - a["committed_audio_frames"]
                for a, b in zip(delayed, repeated, strict=True))
    if extra != base["total"] or extra != other["total"]:
        raise ValueError("Repeated KV growth differs from actual receipts")
    return extra

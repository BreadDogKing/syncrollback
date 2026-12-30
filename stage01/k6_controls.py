"""Explicit causal and retrospective development budget controls."""
from fractions import Fraction
from random import Random


def frozen_global_fixed(cuts: int, offset: int, mean=Fraction(3170, 325)) -> list[int]:
    """Carry fractional credit across utterances in a fixed manifest order."""
    if any(type(n) is not int or n < 0 for n in (cuts, offset)):
        raise ValueError("Invalid cut count or offset")
    rate = Fraction(mean)
    if not 0 <= rate <= 35:
        raise ValueError("Invalid frozen budget")
    return [int((i + 1) * rate) - int(i * rate) for i in range(offset, offset + cuts)]


def clip_control(name: str, replay: list[int], *, seed: int) -> list[int]:
    """Retrospective controls consume a complete realized schedule."""
    if any(type(v) is not int or not 0 <= v <= 35 for v in replay):
        raise ValueError("Invalid replay")
    values = replay.copy()
    if name == "Shuffle@clip":
        if type(seed) is not int:
            raise ValueError("Invalid shuffle seed")
        Random(seed).shuffle(values)
    elif name == "Uniform@clip" and values:
        return frozen_global_fixed(len(values), 0, Fraction(sum(values), len(values)))
    elif name not in {"Replay@arm", "Uniform@clip"}:
        raise ValueError("Unknown retrospective control")
    return values


def check_receipts(turns, *, strict=False, samples=None, spf=320, chunk=15360):
    """Validate grid, measured carry and conservation. Only whole deferrals may exceed 35."""
    turns = list(turns)
    if not turns:
        raise ValueError("Missing physical final turn")
    previous = 0
    cursor = 0
    for i, t in enumerate(turns):
        final = i == len(turns) - 1
        r = t["R_frames"]
        actual = t.get("actual_resubmitted_old_frames", t.get("actual_retained_frames"))
        for v in (r, actual, t.get("actual_retained_frames", actual)):
            if type(v) is not int or v < 0:
                raise ValueError("Invalid frame count")
        if actual != previous or t.get("actual_retained_frames", actual) != actual:
            raise ValueError(f"Old-frame receipt mismatch at turn {i}")
        if t["is_final_turn"] is not final or (final and r):
            raise ValueError("Physical final turn must drain")
        deferred = (t.get("defer_empty") is True and not final and not t.get("accepted_ids")
                    and r == t.get("deferred_empty_frames") == t.get("encoder_valid_frames")
                    and t.get("committed_audio_frames") == 0)
        if r > 35 and not deferred:
            raise ValueError("Excess tail outside whole-turn deferral")
        if strict:
            if (type(samples) is not int or samples <= 0 or t.get("source_verified") is not True
                    or type(chunk) is not int or type(spf) is not int or chunk <= 0 or spf <= 0
                    or chunk % spf or cursor >= samples):
                raise ValueError("Missing source receipt or invalid grid")
            coordinates = ("new_start_sample", "end_sample", "encoder_valid_frames", "raw_slice_start_sample",
                           "received_start_sample", "llm_draft_start_sample", "encoder_start_sample",
                           "raw_start_frame", "raw_end_frame", "adapted_valid_frames", "llm_old_end_sample",
                           "carried_samples", "committed_audio_frames", "keep_audio_frames",
                           "llm_draft_frames", "llm_draft_end_sample")
            if any(type(t.get(k)) is not int or t[k] < 0 for k in coordinates):
                raise ValueError("Missing source receipt")
            end = min(cursor + chunk, samples)
            start = cursor - actual * spf
            frames = t["encoder_valid_frames"]
            rounded_end = start + frames * spf
            if (t["new_start_sample"] != cursor or t["end_sample"] != end or start < 0
                    or final != (end == samples) or t["raw_slice_start_sample"] != start
                    or t["received_start_sample"] != start or t["llm_draft_start_sample"] != start
                    or t["encoder_start_sample"] + t["raw_start_frame"] * spf != start
                    or t["raw_end_frame"] - t["raw_start_frame"] != frames
                    or t["adapted_valid_frames"] != frames or t["llm_old_end_sample"] != cursor
                    or t["carried_samples"] != actual * spf or frames < actual
                    or t["rounding_samples"] != rounded_end - end
                    or (rounded_end != end and (not final or abs(rounded_end - end) >= spf))):
                raise ValueError(f"Source grid mismatch at turn {i}")
            repeated = t["policy"] in {"repeated_input", "repeated_input_c2"}
            withheld = r if t["policy"].startswith("pre_decode_") else 0
            drained = t.get("drained_empty_frames", 0)
            if drained and not (final and t.get("defer_empty") is True and not t.get("accepted_ids")
                                and drained == frames and t["keep_audio_frames"] == 0):
                raise ValueError("Unverified empty drain")
            if (t["committed_audio_frames"] != t["keep_audio_frames"]
                    or t["keep_audio_frames"] + (0 if repeated and not deferred else r) + drained != frames
                    or t["llm_draft_frames"] + withheld != frames
                    or t["llm_draft_end_sample"] != rounded_end - withheld * spf
                    or t["llm_draft_frames"] < actual):
                raise ValueError(f"Audio conservation mismatch at turn {i}")
            cursor = end
        previous = r


def control_schedule(label, cuts, offset, *, mean, source=None, seed=None):
    """Generate a schedule from its declared origin, never infer origin from values."""
    if label == "FrozenGlobalFixed@dev":
        if source is not None:
            raise ValueError("Frozen rate does not use a replay plan")
        return frozen_global_fixed(cuts, offset)
    if label == "Const-R":
        if source is not None or isinstance(mean, bool) or not 0 <= mean <= 35 or int(mean) != mean:
            raise ValueError("Const-R requires one integer budget")
        return [int(mean)] * cuts
    if source is None or len(source) != cuts:
        raise ValueError("Missing or misaligned source schedule")
    if label == "Shuffle@clip" and type(seed) is not int:
        raise ValueError("Missing shuffle seed")
    return clip_control("Replay@arm" if label.startswith("Replay@") else label, list(source), seed=seed)

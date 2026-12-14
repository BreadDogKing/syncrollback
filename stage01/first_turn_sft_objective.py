"""Strict source slicing and loss accounting for first-turn SFT pairs."""

from hashlib import sha256
import math
from pathlib import Path
import wave


CHUNK = 15360
CAP = 48
PAIR_STRENGTH = 0.25


def read_pcm(row: dict) -> bytes:
    start = row["start_sample"]
    if type(start) is not int or start < 0 or row["cut_samples"] != CHUNK or row["is_final_turn"] is not False:
        raise ValueError("Expected a nonfinal 960-ms PCM slice")
    with wave.open(str(Path(row["wav_path"])), "rb") as source:
        if (source.getnchannels(), source.getframerate(), source.getsampwidth(), source.getcomptype()) != (1, 16000, 2, "NONE"):
            raise ValueError("Expected 16-kHz mono PCM16 WAV")
        if start + CHUNK >= source.getnframes():
            raise ValueError("A nonfinal slice must end before the recording ends")
        source.setpos(start)
        payload = source.readframes(CHUNK)
    if len(payload) != CHUNK * 2 or sha256(payload).hexdigest() != row["pcm_sha256"]:
        raise ValueError("PCM slice did not match the frozen samples")
    return payload


def branch_targets(row: dict, tokenizer, stop_ids, *, expect_body: bool) -> list[tuple[int, list[int]]]:
    text = row["target_text"]
    if (row["cut_samples"] != CHUNK or row["is_final_turn"] is not False
            or not isinstance(text, str) or text != text.strip() or bool(text) != expect_body):
        raise ValueError("Invalid first-turn label or chunk/cue configuration")
    ids = tokenizer.encode(text, add_special_tokens=False)
    forbidden = set(stop_ids) | set(tokenizer.all_special_ids)
    if len(ids) >= CAP or bool(ids) != expect_body or forbidden.intersection(ids):
        raise ValueError("Invalid first-turn target tokenization")
    return [(CHUNK, ids)]


def pair_weights(counts: tuple[int, int], *, mean_pair_labels: float, enabled: bool) -> tuple[float, float]:
    write, wait = counts
    if not 2 <= write <= CAP or wait != 1 or not math.isfinite(mean_pair_labels) or mean_pair_labels <= 0:
        raise ValueError("Write must supervise body and EOS; wait must supervise EOS only")
    if not enabled:
        return 0.0, 0.0
    scale = PAIR_STRENGTH / mean_pair_labels
    return write * scale, wait * scale

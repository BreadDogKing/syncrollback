"""Freeze training-only, matched-history pairs at native sentence gaps."""

from array import array
from collections import Counter
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import re
import sys
import wave


RUN = Path(__file__).resolve().parent
ORIGINAL = RUN.parent / "en_zh_960ms_sft_v2_20261211_r1"
RATE, CHUNK = 16000, 15360


def candidate_rows(records, traces, blocked, smoke_talks, counts):
    for record_bytes, trace_bytes in zip(records, traces, strict=True):
        record, trace = json.loads(record_bytes), json.loads(trace_bytes)
        assert record["id"] == trace["id"] and len(record["turns"]) == len(trace["turns"])
        waveform = Path(record["wav_path"])
        assert waveform.stem not in blocked
        if waveform.stem in smoke_talks:
            counts["excluded_smoke_talk_rows"] += 1
            continue
        native = {sentence["id"]: sentence for sentence in trace["sentences"]}
        turns = trace["turns"]
        origin = trace["original_start_abs"]
        assert origin == round(record["offset_sec"] * RATE)
        for index in range(1, len(turns) - 1):
            prior, current = turns[index - 1:index + 1]
            removed = prior["cleaned_target"]
            if current["cleaned_target"] or current["source_anchors"] or not re.search(r"\w", removed):
                continue
            left, right = current["start_abs"], current["end_abs"]
            assert right - left == CHUNK and left == prior["end_abs"]
            counts["no_completed_source_words"] += 1
            if any(left < item["end_abs"] and item["start_abs"] < right for item in native.values()):
                continue
            if any(item["native_next_start_abs"] is not None and item["end_abs"] <= left
                   and left <= item["native_next_start_abs"] < right for item in native.values()):
                continue
            owners = {anchor["sentence_id"] for anchor in prior["target_anchors"]}
            if len(owners) != 1:
                continue
            closed = native[next(iter(owners))]
            if not prior["start_abs"] <= closed["end_abs"] <= left:
                continue
            history = [turn["target_text"] for turn in record["turns"][:index]]
            if not "".join(history).endswith(closed["cleaned_target"]) or not re.search(r"[。？！!?…][”’」』]?$|\.$", removed):
                continue
            counts["previous_sentence_closed_current_native_gap"] += 1
            if index >= 12 or not 2 <= prior["target_tokens"] <= 24:
                continue
            counts["bounded_prefix_and_target"] += 1
            with wave.open(str(waveform), "rb") as audio:
                assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (RATE, 1, 2)
                audio.setpos(origin)
                pcm = audio.readframes(right - origin)
            assert len(pcm) == 2 * (right - origin) and not record["turns"][index]["is_final_turn"]
            samples = array("h", pcm[-2 * CHUNK:])
            if sys.byteorder != "little":
                samples.byteswap()
            rms = math.sqrt(sum(sample * sample for sample in samples) / CHUNK) / 32768
            dbfs = 20 * math.log10(max(rms, 1e-10))
            if dbfs > -40:
                continue
            counts["prefix_with_quiet_current_pcm"] += 1
            assert history[-1] == removed and record["turns"][index]["target_text"] == ""
            assert max(item["end_abs"] for item in prior["target_anchors"]) <= left
            yield dict(id=record["id"], talk_id=waveform.stem, wav_path=str(waveform), start_sample=origin,
                       current_turn_index=index, cutoff_samples=right - origin, current_turn_rms_dbfs=round(dbfs, 5),
                       prefix_pcm_sha256=sha256(pcm).hexdigest(), complete_history=history,
                       withheld_history=history[:-1] + [""], complete_target_zh="", withheld_target_zh=removed,
                       native_closed_sentence=closed["id"], native_closed_end_sample=closed["end_abs"],
                       natural_end=False, original_manifest_row_sha256=sha256(record_bytes).hexdigest(),
                       original_trace_row_sha256=sha256(trace_bytes).hexdigest())


def main():
    paths = [ORIGINAL / name for name in ("train.jsonl", "data_provenance.jsonl.gz",
                                          "PRIVATE_train_exclude_talks.txt", "smoke.jsonl")]
    blobs = [path.read_bytes() for path in paths]
    hashes = [sha256(blob).hexdigest() for blob in blobs]
    assert hashes[0] == "9a5e7fca385bdf8919cb1487dadcb1745cfab3d9044e6cf338afc1ff4a76048f"
    assert hashes[1] == "23ff00473e7c4f1e49957eba547e9c8e80646ba7d20535acbfc0935aef0c3fa6"
    blocked = set(blobs[2].decode().split())
    smoke_talks = {Path(json.loads(line)["wav_path"]).stem for line in blobs[3].splitlines()}
    records = blobs[0].splitlines()
    assert len(records) == 8000
    traces = (line for line in gzip.decompress(blobs[1]).splitlines() if json.loads(line)["split"] == "train")
    counts = Counter()
    ranked = sorted(candidate_rows(records, traces, blocked, smoke_talks, counts), key=lambda row: sha256(
        f"recovery-aux-gap-20261213:{row['id']}:{row['current_turn_index']}".encode()).digest())
    unique = {}
    for row in ranked:
        unique.setdefault(row["talk_id"], row)
    print(dict(counts), "eligible talk count:", len(unique), flush=True)
    if len(unique) < 96:
        raise ValueError("Too few qualified talks to freeze a useful matched-conditions cohort")
    selected = list(unique.values())[:256]
    assert not set(unique) & (blocked | smoke_talks)
    output = RUN / "PRIVATE_train_gap_pairs.jsonl"
    with output.open("xb") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True).encode() + b"\n")
    audit = {"counts": dict(counts), "eligible_distinct_talks": len(unique), "selected_pairs": len(selected),
             "selected_by_current_turn_index": dict(Counter(row["current_turn_index"] for row in selected)),
             "input_sha256": {str(path): digest for path, digest in zip(paths, hashes)},
             "pair_sha256": sha256(output.read_bytes()).hexdigest(), "confirm50_read": False,
             "normal_sft_labels_changed": False, "scope": "Provisional training-only pairs at quiet native gaps"}
    with (RUN / "audit.json").open("x") as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

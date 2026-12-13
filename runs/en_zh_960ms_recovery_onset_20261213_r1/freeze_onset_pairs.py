"""Build training-only nonfinal recovery pairs when the next sentence has begun."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import wave

from tokenizers import Tokenizer


RUN = Path(__file__).resolve().parent
ORIGINAL = RUN.parent / "en_zh_960ms_sft_v2_20261211_r1"
CHUNK = 15360
EXPECTED = {
    "train.jsonl": "9a5e7fca385bdf8919cb1487dadcb1745cfab3d9044e6cf338afc1ff4a76048f",
    "data_provenance.jsonl.gz": "23ff00473e7c4f1e49957eba547e9c8e80646ba7d20535acbfc0935aef0c3fa6",
}
TOKENIZER_HASH = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def build_candidate(record, trace, index, tokenizer):
    turns = trace["turns"]
    prior, current = turns[index - 1:index + 1]
    removed = prior["cleaned_target"]
    after = current["cleaned_target"]
    if not 2 <= prior["target_tokens"] <= 24 or not re.search(r"[。？！!?…][”’」』]?$", removed):
        return None
    old_owners = {anchor["sentence_id"] for anchor in prior["target_anchors"]}
    new_owners = {anchor["sentence_id"] for anchor in current["source_anchors"]}
    if len(old_owners) != 1 or len(new_owners) != 1 or old_owners == new_owners:
        return None
    native = {item["id"]: item for item in trace["sentences"]}
    closed, subsequent = native[next(iter(old_owners))], native[next(iter(new_owners))]
    start, end = current["start_abs"], current["end_abs"]
    if not (prior["start_abs"] <= closed["end_abs"] <= start and end - start == CHUNK
            and closed["native_next_start_abs"] == subsequent["start_abs"]
            and start <= subsequent["start_abs"] < end):
        return None
    if any(anchor["end_abs"] > start for anchor in prior["target_anchors"]):
        return None
    if any(not start < anchor["end_abs"] <= end for anchor in current["source_anchors"]):
        return None
    if any(anchor["sentence_id"] != subsequent["id"] or anchor["end_abs"] > end
           for anchor in current["target_anchors"]):
        return None
    if bool(after) != bool(current["target_anchors"]):
        return None
    origin = trace["original_start_abs"]
    history = [turn["target_text"] for turn in record["turns"][:index]]
    if not "".join(history).endswith(closed["cleaned_target"]):
        return None
    assert history == [turn["cleaned_target"] for turn in turns[:index]] and history[-1] == removed
    assert record["turns"][index]["target_text"] == after and not record["turns"][index]["is_final_turn"]
    assert origin == round(record["offset_sec"] * 16000) and end - origin == (index + 1) * CHUNK
    combined = removed + after
    assert "".join(history) + after == "".join(history[:-1]) + combined
    output_ids = tokenizer.encode(combined, add_special_tokens=False).ids
    if not 0 < len(output_ids) < 48 or any(tokenizer.id_to_token(token).startswith("<|") for token in output_ids):
        return None
    return {"id": record["id"], "talk_id": Path(record["wav_path"]).stem, "wav_path": record["wav_path"],
            "start_sample": origin, "current_turn_index": index, "cutoff_samples": end - origin,
            "natural_end": False, "complete_history": history, "withheld_history": [*history[:-1], ""],
            "complete_target_zh": after, "withheld_target_zh": combined, "recovery_span_zh": removed,
            "closed_id": closed["id"], "closed_end_abs": closed["end_abs"], "next_id": subsequent["id"],
            "next_start_abs": subsequent["start_abs"], "new_source_anchors": current["source_anchors"],
            "new_target_last_anchor_abs": max((anchor["end_abs"] for anchor in current["target_anchors"]), default=None),
            "withheld_target_tokens": len(output_ids)}


def audio_hash(row):
    with wave.open(row["wav_path"], "rb") as source:
        assert (source.getframerate(), source.getnchannels(), source.getsampwidth()) == (16000, 1, 2)
        assert row["start_sample"] + row["cutoff_samples"] <= source.getnframes()
        source.setpos(row["start_sample"])
        pcm = source.readframes(row["cutoff_samples"])
    assert len(pcm) == 2 * row["cutoff_samples"]
    return sha256(pcm).hexdigest()


def main():
    tokenizer_path = RUN.parents[3] / "models/Qwen3-8B/tokenizer.json"
    assert sha256(tokenizer_path.read_bytes()).hexdigest() == TOKENIZER_HASH
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for file, digest in EXPECTED.items():
        assert sha256((ORIGINAL / file).read_bytes()).hexdigest() == digest
    blocked = set((ORIGINAL / "PRIVATE_train_exclude_talks.txt").read_text().split())
    blocked |= {Path(json.loads(line)["wav_path"]).stem for line in (ORIGINAL / "smoke.jsonl").read_text().splitlines()}
    validation = RUN.parent / "en_zh_960ms_sft_recovery_pairs_20261213_r1/PRIVATE_pairs.jsonl"
    blocked |= {json.loads(line)["talk_id"] for line in validation.read_text().splitlines()}
    strata = defaultdict(list)
    with (ORIGINAL / "train.jsonl").open("rb") as records, gzip.open(ORIGINAL / "data_provenance.jsonl.gz", "rb") as provenance:
        train = ((line, trace) for line in provenance if (trace := json.loads(line))["split"] == "train")
        for record_raw, (trace_raw, trace) in zip(records, train, strict=True):
            record = json.loads(record_raw)
            assert record["id"] == trace["id"] and len(record["turns"]) == len(trace["turns"])
            if Path(record["wav_path"]).stem in blocked:
                continue
            for index in range(1, min(len(record["turns"]) - 1, 12)):
                row = build_candidate(record, trace, index, tokenizer)
                if row is None:
                    continue
                row.update(original_manifest_row_sha256=sha256(record_raw.rstrip(b"\n")).hexdigest(),
                           original_trace_row_sha256=sha256(trace_raw.rstrip(b"\n")).hexdigest())
                strata["write" if row["complete_target_zh"] else "wait"].append(row)
    seen = set()
    arms = {}
    for stratum in ("wait", "write"):
        ranked = sorted(strata[stratum], key=lambda row: (row["current_turn_index"] >= 5, sha256(
            f"onset-recovery-20261213:{row['id']}:{row['current_turn_index']}".encode()).digest()))
        chosen = []
        for row in ranked:
            if row["talk_id"] in seen:
                continue
            row["prefix_pcm_sha256"] = audio_hash(row)
            chosen.append(row)
            seen.add(row["talk_id"])
            if len(chosen) == 128:
                break
        if len(chosen) != 128:
            raise ValueError(f"Not enough strictly matched {stratum} pairs: {len(chosen)}")
        arms[stratum] = chosen
    selected = [row for matched in zip(arms["wait"], arms["write"], strict=True) for row in matched]
    assert len(seen) == len(selected) == 256 and not seen & blocked
    output = RUN / "PRIVATE_train_onset_pairs.jsonl"
    audit = RUN / "audit.json"
    if output.exists() or audit.exists():
        raise FileExistsError("Refusing to rewrite a frozen cohort")
    payload = b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
                       for row in selected)
    summary = {"pairs": len(selected), "sha256": sha256(payload).hexdigest(), "confirm50_opened": False,
               "distinct_talks": len(seen), "blocked_overlap": len(seen & blocked), "tokenizer_sha256": TOKENIZER_HASH,
               "mechanical_candidates": {key: len(value) for key, value in strata.items()},
               "selected_by_complete_target": {key: len(value) for key, value in arms.items()},
               "selected_by_current_turn_index": dict(Counter(row["current_turn_index"] for row in selected)),
               "input_sha256": EXPECTED}
    with output.open("xb") as stream:
        stream.write(payload)
    with audit.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

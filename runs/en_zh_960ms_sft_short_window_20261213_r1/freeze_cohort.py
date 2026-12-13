"""Freeze a row-position-matched natural short-window intervention for Stage A."""

from collections import Counter, defaultdict
import gzip
from itertools import zip_longest
import json
from pathlib import Path
import sys


OUT = Path(__file__).resolve().parent
ORIGINAL = OUT.parent / "en_zh_960ms_sft_v2_20261211_r1"
sys.path.insert(0, str(ORIGINAL))
import prepare_data as data


REPLACE = 1024
SEED = "short-window-20261213-r1"


def compact(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def main() -> None:
    paths = [OUT / name for name in ("train.jsonl", "smoke.jsonl", "PRIVATE_replacements.jsonl.gz", "data_audit.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Refusing to overwrite a frozen cohort")
    blocked, _, _, input_hashes = data.verified_inputs()
    baseline_audit = json.loads((ORIGINAL / "data_audit.json").read_bytes())
    for name in ("train.jsonl", "smoke.jsonl", "data_provenance.jsonl.gz"):
        path = ORIGINAL / name
        input_hashes[str(path)] = data.sha(path)
        assert input_hashes[str(path)] == baseline_audit["manifests_sha256"][name]

    originals, train_rows, identifiers, original_owner, long_bins = [], [], set(), set(), defaultdict(list)
    smoke_talks = {Path(row["wav_path"]).stem for row in data.jsonl(ORIGINAL / "smoke.jsonl")}
    with (ORIGINAL / "train.jsonl").open("rb") as train, gzip.open(ORIGINAL / "data_provenance.jsonl.gz", "rb") as trace:
        old_provenance = (row for line in trace if (row := json.loads(line))["split"] == "train")
        for index, (line, evidence) in enumerate(zip_longest(train, old_provenance)):
            row = json.loads(line)
            assert row["id"] == evidence["id"] and row["id"] not in identifiers
            originals.append(line)
            train_rows.append(row)
            identifiers.add(row["id"])
            original_owner.add(evidence["owner_audio"])
            if len(row["turns"]) > 5 and evidence["kind"] == "short":
                long_bins[evidence["final_frames"]].append(index)
    assert len(identifiers) == len(original_owner) == len(originals) == 8000

    eligible = data.candidate_rows(blocked, 101_464, Counter())
    short = [item for item in eligible if (
        2 * data.CHUNK <= data.span(item[2]["audio"])[2] <= 5 * data.CHUNK
        and item[2]["id"] not in identifiers and item[2]["audio"] not in original_owner
        and Path(data.span(item[2]["audio"])[0]).stem not in smoke_talks
    )]
    owners, sentences, natives = data.link_sentences(short)
    segment, segment_meta = data.segmenter()
    encoder, special = data.tokenizer()
    short_bins, rejected = defaultdict(list), Counter()
    for expanded, _, window in short:
        try:
            wav, start, size = data.span(window["audio"])
            data.require(start + size <= data.wav_size(wav), "wav_bounds")
            group = [(sentences[uid], json.loads(line), natives.get(data.native_key(sentences[uid]["audio"])))
                     for uid, line in owners[window["audio"]]]
            replayed = data.replay_owner(window, group, segment, data.mfa_times)
            row, evidence = data.make_variant(replayed, short=True)
            for turn, tokens in zip(evidence["turns"], data.token_counts(row, encoder, special)):
                turn["target_tokens"] = tokens
            data.written_turns(row, evidence, encoder, special)
        except (OSError, ValueError, ArithmeticError, KeyError, IndexError, TypeError, SyntaxError) as error:
            reason = str(error) if isinstance(error, data.Rejected) else type(error).__name__
            rejected[reason] += 1
            continue
        evidence.update(split="train", expanded_inventory=expanded)
        short_bins[evidence["final_frames"]].append((row, evidence))

    matches = []
    for frames, rows in short_bins.items():
        ranked_old = sorted(long_bins[frames], key=lambda index: data.rank(SEED, train_rows[index]["id"]))
        ranked_new = sorted(rows, key=lambda item: data.rank(SEED, item[0]["id"]))
        matches.extend(zip(ranked_old, ranked_new))
    print(f"SHORT_WINDOW_MATCHES old={sum(map(len, long_bins.values()))} new={sum(map(len, short_bins.values()))} exact={len(matches)}", flush=True)
    if len(matches) < REPLACE:
        raise ValueError(f"Need {REPLACE} same-tail-frame matches; have {len(matches)}")
    chosen = sorted(matches, key=lambda item: data.rank(f"{SEED}:choose", item[1][0]["id"]))[:REPLACE]
    replacement = dict(chosen)
    assert len(replacement) == len({row["id"] for row, _ in replacement.values()}) == REPLACE
    for index, (row, evidence) in chosen:
        baseline = train_rows[index]
        old_tail = baseline["turns"][-1]["end_sample"] - baseline["turns"][-2]["end_sample"]
        assert data.short_tail_frames(old_tail) == evidence["final_frames"]
        assert row["id"] not in identifiers and row["natural_end"] and 2 <= len(row["turns"]) <= 5
        assert Path(row["wav_path"]).stem not in blocked | smoke_talks

    combined = [replacement[index][0] if index in replacement else row for index, row in enumerate(train_rows)]
    assert len({row["id"] for row in combined}) == 8000
    assert len({(row["wav_path"], row["offset_sec"], row["duration_sec"]) for row in combined}) == 8000
    train_bytes = b"".join(compact(replacement[index][0]) if index in replacement else line
                           for index, line in enumerate(originals))
    audit = {"old_manifest_sha256": input_hashes[str(ORIGINAL / "train.jsonl")], "input_sha256": input_hashes,
             "new_manifest_sha256": data.hash_bytes(train_bytes), "rows": len(combined),
             "fixed_exact_tail_frame_matches_available": len(matches), "new_rows": REPLACE,
             "unchanged_positions": len(combined) - REPLACE, "natural_2_to_5_before": sum(
                 row["natural_end"] and 2 <= len(row["turns"]) <= 5 for row in train_rows),
             "natural_2_to_5_after": sum(row["natural_end"] and 2 <= len(row["turns"]) <= 5 for row in combined),
             "replacement_final_frames": Counter(evidence["final_frames"] for _, evidence in replacement.values()),
             "rejected": rejected, "segmentation": segment_meta, "confirm50_opened": False}
    with paths[0].open("xb") as out:
        out.write(train_bytes)
    with paths[1].open("xb") as out:
        out.write((ORIGINAL / "smoke.jsonl").read_bytes())
    with gzip.open(paths[2], "xb") as out:
        for index, (row, evidence) in sorted(chosen):
            out.write(compact({"position": index, "old_id": train_rows[index]["id"], "evidence": evidence}))
    with paths[3].open("xb") as out:
        out.write(compact(audit))
    print("SHORT_WINDOW_COHORT_FROZEN", audit["new_manifest_sha256"], audit["natural_2_to_5_before"], audit["natural_2_to_5_after"], flush=True)


if __name__ == "__main__":
    main()

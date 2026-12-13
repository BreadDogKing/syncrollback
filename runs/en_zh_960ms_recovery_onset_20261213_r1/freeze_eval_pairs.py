"""Reconstruct fresh held-out onset contrasts, without using the confirmation manifest."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from freeze_onset_pairs import ORIGINAL, RUN, audio_hash, build_candidate

sys.path.insert(0, str(ORIGINAL))
import prepare_data as data


def main():
    output = RUN / "PRIVATE_onset_eval_pairs.jsonl"
    audit_path = RUN / "eval_audit.json"
    if output.exists() or audit_path.exists():
        raise FileExistsError("The fresh validation cohort is already frozen")
    blocked, _, _, digests = data.verified_inputs()
    training_manifests = [ORIGINAL / "train.jsonl", ORIGINAL / "smoke.jsonl",
                          RUN.parent / "en_zh_960ms_sft_short_window_20261213_r1/train.jsonl",
                          RUN.parent / "en_zh_960ms_sft_recovery_pairs_20261213_r1/PRIVATE_pairs.jsonl"]
    for manifest in training_manifests:
        blocked.update(Path(row["wav_path"]).stem for row in data.jsonl(manifest))
        digests[str(manifest)] = data.sha(manifest)
    counts = Counter()
    eligible = data.candidate_rows(blocked, 101_464, counts)
    eligible = [entry for entry in eligible if 3 * data.CHUNK <= data.span(entry[2]["audio"])[2] <= 30 * data.CHUNK]
    eligible.sort(key=lambda entry: (entry[0], data.rank("onset eval fresh 20261213 r1", entry[2]["audio"])))
    candidates = eligible[:4096]
    owners, sentences, native_rows = data.link_sentences(candidates)
    segment, segmentation = data.segmenter()
    tokenizer, special = data.tokenizer()
    seen = set()
    strata = defaultdict(list)
    for _, _, window in candidates:
        wav, start, size = data.span(window["audio"])
        talk = Path(wav).stem
        assert talk not in blocked
        if talk in seen:
            continue
        try:
            data.require(start + size <= data.wav_size(wav), "wav_bounds")
            group = [(sentences[uid], json.loads(line), native_rows.get(data.native_key(sentences[uid]["audio"])))
                     for uid, line in owners[window["audio"]]]
            replay = data.replay_owner(window, group, segment, data.mfa_times)
            row, evidence = data.make_variant(replay, short=False)
            for turn, tokens in zip(evidence["turns"], data.token_counts(row, tokenizer, special), strict=True):
                turn["target_tokens"] = tokens
        except (OSError, ValueError, ArithmeticError, KeyError, IndexError, TypeError, SyntaxError) as error:
            counts[f"reject:{error if isinstance(error, data.Rejected) else type(error).__name__}"] += 1
            continue
        counts["mechanical_replay"] += 1
        for index in range(1, min(len(row["turns"]) - 1, 12)):
            pair = build_candidate(row, evidence, index, tokenizer)
            if pair is None:
                continue
            stratum = "write" if pair["complete_target_zh"] else "wait"
            if len(strata[stratum]) >= 12:
                continue
            pair["prefix_pcm_sha256"] = audio_hash(pair)
            pair["closed_sentence"] = next(sent for sent in evidence["sentences"] if sent["id"] == pair["closed_id"])
            pair["next_sentence"] = next(sent for sent in evidence["sentences"] if sent["id"] == pair["next_id"])
            pair["source_text"] = row["source_text"]
            pair["reference_zh"] = row["target_text"]
            strata[stratum].append(pair)
            seen.add(talk)
            break
        if len(seen) == 24:
            break
    print("ONSET_FRESH_INVENTORY", len(eligible), len(candidates), dict(counts),
          {key: len(rows) for key, rows in strata.items()}, flush=True)
    if len(strata["wait"]) != 12 or len(strata["write"]) != 12 or len(seen) != 24:
        raise ValueError("Insufficient talk-disjoint fresh cases; no cohort published")
    selected = [row for matched in zip(strata["wait"], strata["write"], strict=True) for row in matched]
    payload = b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
                       for row in selected)
    audit = {"pairs": len(selected), "pairs_sha256": sha256(payload).hexdigest(), "distinct_talks": len(seen),
             "by_stratum": {key: len(rows) for key, rows in strata.items()}, "training_or_prior_eval_overlap": 0,
             "inventory": dict(counts), "segmentation": segmentation, "input_hashes": digests, "confirm50_opened": False}
    with output.open("xb") as stream:
        stream.write(payload)
    with audit_path.open("x") as stream:
        json.dump(audit, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print("ONSET_FRESH_FROZEN", audit["pairs_sha256"], flush=True)


if __name__ == "__main__":
    main()

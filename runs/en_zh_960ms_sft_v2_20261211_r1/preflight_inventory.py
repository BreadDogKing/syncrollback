"""Freeze the confirm50 membership and audit source evidence for natural short tails."""

import hashlib
import json
import re
import wave
from collections import Counter, defaultdict
from pathlib import Path

from stage01.prepare_pilot_960ms import DATA, DEV, GATE, INVENTORY, PILOT, REVIEW, ROOT, TRAIN, jsonl, sha, talk_of, tsv


OUT = Path(__file__).resolve().parent
DEV_INVENTORY = INVENTORY / "dev_from_train_inventory.jsonl"
TRAIN_INVENTORY = INVENTORY / "train_inventory.jsonl"
FIXED_PREFIX = ROOT / "runs/en_zh_960ms_fixed_prefix_20261211_r1/PRIVATE_selection.json"
PREVIOUS_TRAIN = ROOT / "runs/en_zh_960ms_pilot_20261211_r1/train.jsonl"
SIDECAR = DATA / "intermediate/deepseek_v41_flash_comet_qe_20260922"
LITERAL_ESCAPE = re.compile(r"\\(?:[nrt\"']|u[0-9a-fA-F]{4})|[\r\n\t]")


def write_json(name, value):
    with (OUT / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def wav_talks(path):
    return {Path(row["wav_path"]).stem for row in jsonl(path)}


def span(audio):
    wav, offset, size = audio.rsplit(":", 2)
    return wav, int(offset), int(size)


def stable_rank(value):
    return hashlib.sha256(f"syncrollback-v2-confirm50-v1:{value}".encode()).hexdigest()


def freeze():
    official_test = {path.stem for path in (DATA / "data/tst-COMMON/wav").glob("*.wav")}
    test_from_tsv = {talk_of(row["audio"]) for row in tsv(DATA / "tst-COMMON.tsv")}
    require_talks = official_test | test_from_tsv
    if len(official_test) != 28 or len(require_talks) != 28 or "ted_426" not in require_talks:
        raise ValueError("Unexpected tst-COMMON talk inventory")
    blocked = {
        "tst-COMMON": require_talks,
        "official_dev_wav": {path.stem for path in (DATA / "data/dev/wav").glob("*.wav")},
        "official_dev_tsv": {talk_of(row["audio"]) for row in tsv(DATA / "dev.tsv")},
        "specified_dev": {talk_of(row["audio"]) for row in tsv(DEV)},
        "combined_35": wav_talks(GATE),
        "pilot_200": wav_talks(PILOT / "pilot_200.jsonl"),
        "protocol_holdout_20": wav_talks(PILOT / "protocol_holdout_20.jsonl"),
        "W01-W24": {row["talk"] for row in json.loads(REVIEW.read_bytes())["windows"]},
        "previous_fixed_prefix_F01-F12": {row["talk"] for row in json.loads(FIXED_PREFIX.read_bytes())["cases"]},
    }
    blocked_all = set().union(*blocked.values())
    confirm_forbidden = blocked_all | wav_talks(PREVIOUS_TRAIN)
    dev_rows = list(jsonl(DEV_INVENTORY))
    train_forbidden = blocked_all | {talk_of(row["audio"]) for row in dev_rows}
    owners = {row["audio"]: row for row in jsonl(TRAIN_INVENTORY)
              if row["timestamp_status"] == "exact" and talk_of(row["audio"]) not in train_forbidden}
    eligible = {row["id"]: row for row in dev_rows if row["timestamp_status"] == "exact"
                and row["source_replay_exact"] and row["target_replay_exact"]
                and talk_of(row["audio"]) not in confirm_forbidden}
    ordinary = 0
    by_talk = {}
    for row in tsv(TRAIN):
        if row["audio"] in owners:
            ordinary += not bool(LITERAL_ESCAPE.search(row["tgt_text"]))
        if row["id"] not in eligible:
            continue
        if row["audio"] != eligible[row["id"]]["audio"]:
            raise ValueError(f"Source drift: {row['id']}")
        wav, start, size = span(row["audio"])
        with wave.open(wav, "rb") as header:
            geometry = header.getnchannels(), header.getframerate(), header.getsampwidth()
            if geometry != (1, 16000, 2) or start < 0 or size < 1 or start + size > header.getnframes():
                continue
        if not row["src_text"].strip() or not row["tgt_text"].strip() or LITERAL_ESCAPE.search(row["tgt_text"]):
            continue
        talk = Path(wav).stem
        if talk not in by_talk or stable_rank(row["id"]) < stable_rank(by_talk[talk]["id"]):
            by_talk[talk] = {"id": row["id"], "wav_path": wav, "offset_sec": start / 16000,
                             "duration_sec": size / 16000, "source_text": row["src_text"],
                             "target_text": row["tgt_text"]}
    talks = sorted(by_talk, key=stable_rank)[:50]
    if len(talks) != 50 or not set(talks) <= train_forbidden or set(talks) & confirm_forbidden:
        raise ValueError("Insufficient disjoint confirmation talks")
    confirm_path = OUT / "PRIVATE_confirm50.jsonl"
    with confirm_path.open("x", encoding="utf-8") as stream:
        for talk in talks:
            stream.write(json.dumps(by_talk[talk], ensure_ascii=False) + "\n")
    confirm_path.chmod(0o600)
    excludes_path = OUT / "PRIVATE_train_exclude_talks.txt"
    with excludes_path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(sorted(train_forbidden)) + "\n")
    write_json("confirm50_lock.json", {
        "status": "frozen_not_decoded", "n": len(talks), "distinct_talks": len(set(talks)),
        "eligible_distinct_talks": len(by_talk), "selection": "stable_sha256_one_owner_window_per_talk",
        "manifest_sha256": sha(confirm_path), "train_exclusion_sha256": sha(excludes_path),
        "official_test_wav_count": len(official_test), "official_test_tsv_count": len(test_from_tsv),
        "official_test_wav_only": sorted(official_test - test_from_tsv),
        "train_exclusion_counts_by_input": {**{name: len(group) for name, group in blocked.items()},
                                            "dev_from_train_inventory": len({talk_of(row['audio']) for row in dev_rows}),
                                            "union": len(train_forbidden)},
        "inputs_sha256": {str(path): sha(path) for path in (
            DEV_INVENTORY, TRAIN_INVENTORY, TRAIN, DEV, GATE, REVIEW, FIXED_PREFIX, PREVIOUS_TRAIN,
            DATA / "dev.tsv", DATA / "tst-COMMON.tsv", PILOT / "pilot_200.jsonl", PILOT / "protocol_holdout_20.jsonl")},
        "policy": "Only the selected checkpoint and matched base_v2, after Stage A lock. No tuning, smoke or training.",
    })
    print(f"confirm50: {sha(confirm_path)} | eligible talks {len(by_talk)} | train exclusions {len(train_forbidden)}", flush=True)
    return owners, ordinary


def count_tails(owners, ordinary):
    sidecar = SIDECAR / "train_comet_high_v3_mfa_word_chunk_traj_30_cache.audit.jsonl"
    raw = SIDECAR / "train_comet_high_v3.tsv"
    linked = defaultdict(list)
    for entry in jsonl(sidecar):
        if entry.get("owner_audio") in owners and entry.get("status") == "accepted":
            linked[entry["owner_audio"]].append((entry["id"], entry["source_word_chunks"]))
    raw_ids = {uid for group in linked.values() for uid, _ in group}
    raw_rows = {row["id"]: row for row in tsv(raw) if row["id"] in raw_ids}
    if raw_rows.keys() != raw_ids:
        raise ValueError("Missing native sentence extents")
    counts = Counter()
    for owner, group in linked.items():
        owner_wav, owner_start, owner_size = span(owner)
        if len(group) != owners[owner]["sentences"]:
            counts["bad_owner_cardinality"] += 1
            continue
        all_ends = []
        for uid, entries in group:
            row = raw_rows[uid]
            wav, start, size = span(row["audio"])
            endpoints = [item["end_frame"] for item in entries]
            if not endpoints or wav != owner_wav or not all(start <= value <= start + size for value in endpoints):
                break
            all_ends.extend(endpoints)
            if size > 15360 and 0 < size % 15360 < 15200 and not LITERAL_ESCAPE.search(row["tgt_text"]):
                counts["native_sentence_short_tail_upper_bound"] += 1
        else:
            final_cut = max(sum(span(raw_rows[uid]["audio"])[1:]) for uid, _ in group)
            tail = final_cut - (owner_start + owner_size - 15360)
            if 0 < tail < 15200 and max(all_ends) <= final_cut:
                counts["unchanged_window_last_slot_natural_short_tail_upper_bound"] += 1
            continue
        counts["skip_invalid_owned_sentence_geometry"] += 1
    write_json("inventory_preflight.json", {
        "scope": "mechanical supply upper bound, not training manifest or semantic audit",
        "ordinary_current_exact_no_escape": ordinary, "eligible_exact_owner_windows": len(owners),
        "counts": counts, "sidecar_sha256": sha(sidecar), "original_sentence_tsv_sha256": sha(raw),
    })
    print(f"ordinary {ordinary}; tail supply {dict(counts)}", flush=True)


if __name__ == "__main__":
    count_tails(*freeze())

"""Materialize the pinned En→Zh 960 ms exploratory LoRA manifest."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[1] / "data-set/Must-C/en-zh"
INVENTORY = ROOT / "runs/en_zh_release_inventory_20261210_r1"
TRAIN = DATA / "train_comet_high_v3_mfa_word_chunk_traj_30_cache.tsv"
DEV = DATA / "dev_comet_high_v2_mfa_word_chunk_traj_30.tsv"
REVIEW = ROOT / "runs/en_zh_prefix_blind_20261210_r1/review_key.json"
GATE = ROOT / "runs/en_zh_acoustic_gate_20261209_r1/combined_35.jsonl"
PILOT = ROOT / "runs/stage1_pilot_manifest_20261209_r2"
CHUNK = 15360
RATE = 16000


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tsv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)


def jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def talk_of(audio: str) -> str:
    return Path(audio.rsplit(":", 2)[0]).stem


def make_record(raw: dict, inventory: dict) -> dict:
    if (raw["id"] != inventory["id"] or raw["audio"] != inventory["audio"]
            or inventory["timestamp_status"] != "exact"
            or any(inventory[key] is not True for key in ("target_replay_exact", "source_replay_exact"))
            or (raw["src_lang"], raw["tgt_lang"]) != ("en", "zh")):
        raise ValueError(f"{raw['id']}: row drift from mechanical inventory")
    wav, start_text, size_text = raw["audio"].rsplit(":", 2)
    start, size = int(start_text), int(size_text)
    ends = [*range(CHUNK, size, CHUNK), size]
    try:
        labels = ast.literal_eval(raw["trajectory"])
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"{raw['id']}: malformed trajectory") from exc
    if (not Path(wav).is_absolute() or start < 0 or size <= 0 or size != int(raw["n_frames"])
            or not isinstance(labels, list) or len(labels) != len(ends) or len(ends) != inventory["turns"]
            or any(not isinstance(label, str) for label in labels)
            or "".join(labels) != raw["tgt_text"] or not raw["tgt_text"].strip()):
        raise ValueError(f"{raw['id']}: audio grid or target reconstruction mismatch")
    return {
        "id": raw["id"], "wav_path": wav, "offset_sec": start / RATE, "duration_sec": size / RATE,
        "source_text": raw["src_text"], "target_text": raw["tgt_text"],
        "turns": [dict(turn_index=index, end_sample=end, is_final_turn=index + 1 == len(ends),
                       target_text=label) for index, (end, label) in enumerate(zip(ends, labels))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audited = json.loads((INVENTORY / "verified_inventory.json").read_text(encoding="utf-8"))
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    inv_path = INVENTORY / "train_inventory.jsonl"
    dev_inv_path = INVENTORY / "dev_from_train_inventory.jsonl"
    expected = {
        TRAIN: "b46739318fe3ba70a93f1abd97e7f1851a9747515329466c12a785ee55a75365",
        DEV: "983acf43cb91900d22c6f3e3fcb431ef93a08590d9b5c8e07de25f9abf3b131d",
        inv_path: audited["split"]["train"]["inventory_sha256"],
        dev_inv_path: audited["split"]["dev_from_train"]["inventory_sha256"],
    }
    if (expected[TRAIN] != audited["inventory_source_sha256"]
            or review["source_sha256"] != expected[TRAIN]
            or review["inventory_sha256"] != expected[inv_path]
            or any(sha(path) != value for path, value in expected.items())):
        raise ValueError("Pinned dataset/inventory provenance mismatch")
    blocked = {window["talk"] for window in review["windows"]}
    if len(blocked) != 24:
        raise ValueError("Expected 24 disjoint blinded-review talks")
    blocked.update(talk_of(row["audio"]) for row in tsv(DEV))
    blocked.update(talk_of(row["audio"]) for row in jsonl(dev_inv_path))
    for path, rows in ((GATE, 35), (PILOT / "pilot_200.jsonl", 200),
                       (PILOT / "protocol_holdout_20.jsonl", 20)):
        members = list(jsonl(path))
        if len({row["id"] for row in members}) != rows or len(members) != rows:
            raise ValueError(f"{path}: held-out manifest coverage drift")
        blocked.update(Path(row["wav_path"]).stem for row in members)
        expected[path] = sha(path)
    expected[REVIEW] = sha(REVIEW)
    exact = [row for row in jsonl(inv_path) if row["timestamp_status"] == "exact"]
    inventory = {row["id"]: row for row in exact}
    if len(exact) != len(inventory) or len(inventory) != 5991:
        raise ValueError("Expected 5,991 unique mechanically exact windows")
    eligible, encountered, dropped = [], set(), Counter()
    for raw in tsv(TRAIN):
        uid = raw["id"]
        if uid not in inventory:
            continue
        if uid in encountered:
            raise ValueError(f"Duplicate Train ID {uid}")
        encountered.add(uid)
        row = make_record(raw, inventory[uid])
        if Path(row["wav_path"]).stem in blocked:
            dropped["blocked_talk"] += 1
            continue
        if re.search(r"\\(?:[nrt\"']|u[0-9a-fA-F]{4})|[\r\n\t]", row["target_text"]):
            dropped["possible_literal_escape"] += 1
            continue
        eligible.append(row)
    if encountered != set(inventory) or len(eligible) < 4096:
        raise ValueError("Incomplete source join or insufficient eligible windows")
    eligible.sort(key=lambda row: hashlib.sha256(
        f"en-zh-960ms-exploratory-r1:{row['id']}".encode()).hexdigest())
    selected = eligible[:4096]
    args.output.mkdir()
    manifest = args.output / "train.jsonl"
    with manifest.open("x", encoding="utf-8") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    turns = [turn for row in selected for turn in row["turns"]]
    report = {
        "scope": "user-authorized_exploratory_pilot_not_bilingual_label_acceptance",
        "raw_review_files_verified": False, "bilingual_labels_certified": False,
        "selected": len(selected), "mechanically_eligible": len(eligible), "dropped": dict(dropped),
        "blocked_talks": len(blocked), "selected_talks": len({Path(row["wav_path"]).stem for row in selected}),
        "turns": len(turns), "empty_turns": sum(turn["target_text"] == "" for turn in turns),
        "empty_final_turns": sum(row["turns"][-1]["target_text"] == "" for row in selected),
        "short_tails": sum(row["turns"][-1]["end_sample"] % CHUNK != 0 for row in selected),
        "chunk_samples": CHUNK, "inputs_sha256": {str(path): value for path, value in expected.items()},
        "manifest_sha256": sha(manifest),
    }
    with (args.output / "manifest_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("PILOT_960MS_MANIFEST_BUILT", len(selected), len(eligible), report["manifest_sha256"], flush=True)


if __name__ == "__main__":
    main()

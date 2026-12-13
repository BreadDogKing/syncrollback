"""Construct the three private listening sessions from frozen experiment artifacts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from stage01.blind_listening import RATE, STEP, digest, install_session, write_json


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _pinned(path: Path, expected: str) -> None:
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"Frozen input hash mismatch: {path.name}")


def _schedule(size: int) -> list[int]:
    return [*range(STEP, size, STEP), size]


def _audio_span(spec: str) -> dict:
    wav, start, length = spec.rsplit(":", 2)
    return {"wav": wav, "offset": int(start), "ends": _schedule(int(length))}


def track_a(pilot: Path, blind: Path) -> tuple[dict, list[Path]]:
    key_file = blind / "review_key.json"
    expected_key = "d0d14db9cc5ce883f7eb4602e93a7a9a63acb5cf0bd8d3da426f74844f6ef29d"
    _pinned(key_file, expected_key)
    public_file = pilot / "wait_review_66.jsonl"
    private_file = pilot / "wait_review_PRIVATE_key.jsonl"
    inputs = [key_file, public_file, private_file]
    public, private = _jsonl(public_file), _jsonl(private_file)
    public_by_id = {item["review_id"]: item for item in public}
    if len(public) != len(public_by_id) or len(private) != 66:
        raise ValueError("Invalid empty-cut input cardinality")
    indexed = {(item["case"], item["round"]): public_by_id[item["review_id"]] for item in private}
    if len(indexed) != 66 or set(public_by_id) != {item["review_id"] for item in private}:
        raise ValueError("Invalid empty-cut join")
    windows, seen = {}, set()
    for row in _json(key_file)["windows"]:
        old_case = row["case"]
        path = blind / "packets" / f"{old_case}.jsonl"
        _pinned(path, row["packet_sha256"])
        inputs.append(path)
        packet = _jsonl(path)
        span = _audio_span(row["audio"])
        if len(packet) != row["rounds"] or len(packet) != len(span["ends"]):
            raise ValueError("Blind-window ledger coverage differs from waveform")
        nonempty, selected = [], {}
        history, heard = "", ""
        for turn, original in enumerate(packet, 1):
            if (original["case"], original["round"], original["committed_zh"]) != (old_case, turn, history):
                raise ValueError("Original trajectory history drift")
            old_key = (old_case, turn)
            if original["new_zh"].strip():
                nonempty.append(original)
            if original["new_en"].strip() and not original["new_zh"].strip():
                entry = indexed.get(old_key)
                if entry is not None:
                    if (entry["heard_en"], entry["committed_zh"]) != (original["heard_en"], history):
                        raise ValueError("Frozen empty-cut evidence drift")
                    selected[str(turn)] = {"history": history, "kind": "empty_label", "current_text": original["new_zh"],
                                           "prior_cut_key": entry["review_id"]}
                    seen.add(old_key)
            if not original["heard_en"].startswith(heard):
                raise ValueError("Source prefix is not monotone")
            heard = original["heard_en"]
            history += original["new_zh"]
        witness = min(nonempty, key=lambda item: digest(f"track-A-20261211:{old_case}:{item['round']}".encode()))
        selected[str(witness["round"])] = {"history": witness["committed_zh"], "kind": "nonempty_label",
                                            "current_text": witness["new_zh"]}
        windows[f"A{len(windows)+1:02d}"] = {**span, "review": selected, "source_case": old_case}
    if seen != indexed.keys() or len(windows) != 24:
        raise ValueError("Missing window or originally frozen cut")
    return windows, inputs


def track_b(pilot: Path) -> tuple[dict, list[Path]]:
    entries, inputs = [], []
    counts = Counter()
    for split, expected in [("sanity15", (15, 93, 30, 12)), ("holdout20", (20, 125, 47, 15))]:
        manifest_path = pilot / f"{split}.jsonl"
        path = pilot / "npu_run" / f"{split}_candidate"
        prediction_path, ledger_path, summary_path = (path / filename for filename in
                                                       ("instances.omnisteval.jsonl", "turn_audit.jsonl", "run_summary.json"))
        inputs.extend([manifest_path, prediction_path, ledger_path, summary_path])
        manifest, ledger, predictions = map(_jsonl, (manifest_path, ledger_path, prediction_path))
        indices = {row["id"] for row in manifest}
        hyp = {row["index"]: row["prediction"] for row in predictions}
        config = _json(summary_path)
        conf_fields = ("policy", "chunk_ms", "streaming_prompt_mode", "whisper_left_context_ms",
                       "whisper_do_normalize", "whisper_padding_mask", "external_tail_truncation_enabled")
        if ([config[field] for field in conf_fields] != ["no_retain", 960, "standard", 0, True, False, False]
                or len(manifest) != len(indices) or len(predictions) != len(hyp) or hyp.keys() != indices
                or (len(manifest), len(ledger)) != expected[:2]):
            raise ValueError(f"{split}: prediction coverage or decode configuration drift")
        groups = defaultdict(list)
        for item in ledger:
            groups[item["utt_id"]].append(item)
        if groups.keys() != indices:
            raise ValueError("Missing or extra decode ledger ID")
        for record in manifest:
            uid = record["id"]
            ends = _schedule(round(record["duration_sec"] * RATE))
            if len(groups[uid]) != len(ends):
                raise ValueError(f"{uid}: missing decode rounds")
            history, start, selected, nonempty = "", 0, {}, []
            for index, (end, row) in enumerate(zip(ends, groups[uid])):
                final = index + 1 == len(ends)
                if (row["turn_idx"] != index or row["is_final_turn"] is not final or row["policy"] != "no_retain"
                        or round(row["chunk_start_ms"] * 16) != start or round(row["chunk_end_ms"] * 16) != end
                        or row["actual_resubmitted_old_frames"] != 0 or row["external_rule_truncated"]
                        or row["stop_reason"] != "eos" or row["model_emitted_eos"] is not True
                        or row["raw_draft_tokens"] != row["accepted_tokens"]):
                    raise ValueError(f"{uid}: mismatched streaming ledger at round {index+1}")
                evidence = {"history": history, "current_text": row["accepted_text"]}
                if not row["accepted_tokens"]:
                    if row["accepted_text"] or row["immediate_eos_wait"] is not True:
                        raise ValueError("Action is not a natural immediate EOS")
                    selected[str(index+1)] = {**evidence, "kind": "blank_eos"}
                    counts[(split, final)] += 1
                elif row["accepted_text"].strip():
                    nonempty.append((index+1, evidence))
                history += row["accepted_text"]
                start = end
            if history != hyp[uid]:
                raise ValueError(f"{uid}: accepted history does not reconstruct decoded text")
            number, witness = min(nonempty, key=lambda pair: digest(f"track-B-20261211:{split}:{uid}:{pair[0]}".encode()))
            selected[str(number)] = {**witness, "kind": "masking_nonempty"}
            entries.append((uid, {"wav": record["wav_path"], "offset": round(record["offset_sec"] * RATE),
                                  "ends": ends, "review": selected, "source_id": uid, "split": split}))
        if tuple(counts[(split, final)] for final in (False, True)) != expected[2:]:
            raise ValueError(f"{split}: natural blank-EOS coverage drift")
    entries.sort(key=lambda pair: digest(f"track-B-20261211:{pair[0]}".encode()))
    return {f"B{number:02d}": row for number, (_, row) in enumerate(entries, 1)}, inputs


def track_c(fixed: Path) -> tuple[dict, list[Path]]:
    path = fixed / "PRIVATE_selection.json"
    _pinned(path, "a6b789124b3a0fba66ad077de5fbe782ab71442736557cf1f027e82f1a44e0d1")
    windows = {}
    for row in _json(path)["cases"]:
        span = _audio_span(row["audio"])
        if row["ends"] != span["ends"]:
            raise ValueError("Frozen pipe-smoke geometry drift")
        windows[row["case"]] = {**span, "pcm_sha256": row["pcm16_sha256"], "review": {
            str(turn): {"history": "", "kind": "pipeline"} for turn in range(1, len(row["ends"])+1)}}
    if len(windows) != 12 or sum(len(row["ends"]) for row in windows.values()) != 48:
        raise ValueError("Missing frozen F01–F12 rows")
    return windows, [path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=("A", "B", "C"))
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = args.runs.resolve()
    pilot = runs / "en_zh_960ms_pilot_20261211_r1"
    if args.track == "A":
        windows, inputs = track_a(pilot, runs / "en_zh_prefix_blind_20261210_r1")
    elif args.track == "B":
        windows, inputs = track_b(pilot)
    else:
        windows, inputs = track_c(runs / "en_zh_960ms_fixed_prefix_20261211_r1")
    pins = {str(path): digest(path.read_bytes()) for path in inputs}
    install_session(args.output, args.track, windows, pins)
    counts = Counter(item["kind"] for row in windows.values() for item in row["review"].values())
    write_json(args.output / "PRIVATE_build_summary.json", {"track": args.track, "windows": len(windows), "cuts": counts,
               "labels_acquired": 0, "session_sha256": digest((args.output / "PRIVATE_session.json").read_bytes())})
    print(args.track, len(windows), json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()

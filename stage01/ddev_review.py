"""Controlled D_dev preparation. No model calls, strategy names or full future audio in blind forms."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import secrets
import math
from zipfile import ZIP_DEFLATED, ZipFile
import wave

from stage01.causal_boundaries import fixed_quota

SUPPORTED_DYNAMIC_ARMS = (
    "probe_only", "semantic_only", "sync_holdback_no_trunc", "sync_rollback_full",
    "sync_rollback_v1", "sync_rollback_v2", "sync_rollback_v3",
)


def fixed_schedules(receipts, groups, *, seed=20261216):
    """Derive separate schedules from actual next-turn receipts including the last turn."""
    result = {}
    if set(receipts) - set(SUPPORTED_DYNAMIC_ARMS):
        raise ValueError("Unknown dynamic arm in Fixed schedule inputs")
    for arm in SUPPORTED_DYNAMIC_ARMS:
        if arm not in receipts:
            continue
        records = receipts[arm]
        if set(records) != set(groups):
            raise ValueError("Incomplete dynamic arm")
        schedules = {}
        for group in sorted(set(groups.values())):
            ids = sorted(k for k, v in groups.items() if v == group)
            random.Random(f"{seed}/{group}").shuffle(ids)
            total = cuts = 0
            for key in ids:
                turns = records[key]
                if (not turns or any(type(t[k]) is not int or not 0 <= t[k] <= 35
                                     for t in turns for k in ("R_frames", "actual_resubmitted_old_frames"))
                        or not turns[-1]["is_final_turn"] or turns[-1]["R_frames"]
                        or any(t["is_final_turn"] for t in turns[:-1])
                        or [t["actual_resubmitted_old_frames"] for t in turns] !=
                        [0]+[t["R_frames"] for t in turns[:-1]]):
                    raise ValueError("Unbalanced old-frame receipts")
                cuts += len(turns)-1
                total += sum(t["actual_resubmitted_old_frames"] for t in turns)
            offset = 0
            for key in ids:
                count = len(records[key])-1
                schedules[key] = [fixed_quota(i, total, cuts) for i in range(offset, offset+count)]
                offset += count
            if sum(sum(schedules[k]) for k in ids) != total:
                raise ValueError("Fixed allocation drift")
        result["Fixed@"+arm] = schedules
    return result


def matching_fixed_schedules(candidate, existing):
    """Return only Fixed tables with identical IDs and every per-cut quota."""
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("Candidate Fixed schedule is empty")
    if any(not isinstance(row, list) or any(type(value) is not int for value in row)
           for row in candidate.values()):
        raise ValueError("Candidate Fixed schedule has invalid rows")
    matches = []
    for name, table in existing.items():
        if not isinstance(table, dict) or set(table) != set(candidate):
            continue
        if all(table[key] == candidate[key] for key in candidate):
            matches.append(name)
    return sorted(matches)


def validate_calibration(folds, records):
    """Require each evaluation fold to be absent from every fitted parameter's training data."""
    if len(folds) != 40 or sorted(folds.values()) != sorted(list(range(5))*8):
        raise ValueError("Expected five talk folds of eight")
    records = {int(key): value for key, value in records.items()}
    if set(records) != set(range(5)):
        raise ValueError("Missing fold calibration")
    for fold, row in records.items():
        train = {t for t, k in folds.items() if k != fold}
        if (set(row["fit_talks"]) != train or len(row["fit_talks"]) != len(train)
                or row.get("heldout_fold", fold) != fold):
            raise ValueError("Fold leakage")
        if row.get("fit_talks_sha256"):
            expected_hash = sha256("\n".join(sorted(train)).encode()).hexdigest()
            if row["fit_talks_sha256"] != expected_hash:
                raise ValueError("Fold training-talk hash mismatch")
        # low gates attention mass, high gates median absolute deviation in frames.
        if not (all(type(row[k]) in (int, float) and math.isfinite(row[k])
                    for k in ("low", "high", "tau_commit"))
                and 0 <= row["low"] <= 1 and row["high"] >= 0 and 0 <= row["tau_commit"] <= 1):
            raise ValueError("Invalid threshold")


def resolve_ddev_run_config(records, protocol, *, fixed_schedule=None, fixed_schedule_arm=None):
    """Resolve only pre-frozen fold parameters and one named, measured-budget schedule."""
    folds = {str(talk): int(fold) for talk, fold in protocol.get("folds", {}).items()}
    calibration = {int(fold): row for fold, row in protocol.get("fold_calibration", {}).items()}
    validate_calibration(folds, calibration)
    parameters_by_id = {}
    for record in records:
        rid = str(record.get("id") or record.get("utt_id") or "")
        talk = str(record.get("talk") or "")
        if not rid or rid in parameters_by_id or talk not in folds:
            raise ValueError(f"Missing frozen talk fold for record {rid!r}")
        row = calibration[folds[talk]]
        if not row.get("fit_talks_sha256"):
            raise ValueError("Missing fold training-talk hash")
        parameters_by_id[rid] = dict(low=row["low"], high=row["high"],
                                      tau_commit=row["tau_commit"], fold=folds[talk],
                                      fit_talks_sha256=row.get("fit_talks_sha256"),
                                      uncalibrated_default_fallback=bool(
                                          row.get("uncalibrated_default_fallback", False)))

    quotas_by_id = None
    if fixed_schedule is not None:
        if fixed_schedule_arm not in SUPPORTED_DYNAMIC_ARMS:
            raise ValueError("A named dynamic arm is required for Fixed@* schedules")
        name = "Fixed@" + fixed_schedule_arm
        table = fixed_schedule.get(name)
        if not isinstance(table, dict):
            raise ValueError(f"Missing measured schedule {name}")
        expected_ids = {str(r.get("id") or r.get("utt_id") or "") for r in records}
        if set(table) != expected_ids:
            raise ValueError("Fixed schedule is missing manifest sample IDs")
        for record in records:
            key = record.get("id") or record.get("utt_id")
            if not isinstance(table[key], list) or ("samples" in record and
                    len(table[key]) != (record["samples"] - 1)//15360):
                raise ValueError("Fixed schedule cut count mismatch")
        quotas_by_id = {key: list(table[key]) for key in expected_ids}
        if any(not all(type(value) is int and 0 <= value <= 35 for value in row) for row in quotas_by_id.values()):
            raise ValueError("Fixed schedule quota outside the 35-frame cap")
    elif fixed_schedule_arm is not None:
        raise ValueError("A Fixed@* arm name requires a measured schedule")
    return parameters_by_id, quotas_by_id


def _write_history_stage(stage, rows, audio, *, seed):
    stage.mkdir(mode=0o700, parents=False, exist_ok=False)
    (stage / "audio").mkdir(mode=0o700)
    manifest = {}
    for row in rows:
        alias = row["case_id"]
        with wave.open(str(audio[row["_source_code"]])) as src:
            if src.getparams()[:3] != (1, 2, 16000) or row["_cut_sample"] > src.getnframes():
                raise ValueError("Bad prefix")
            pcm = src.readframes(row["_cut_sample"])
        if len(pcm) != row["_cut_sample"] * 2:
            raise ValueError("Truncated prefix")
        path = stage / "audio" / f"{alias}.wav"
        with wave.open(str(path), "wb") as dst:
            dst.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            dst.writeframes(pcm)
        digest = sha256(pcm).hexdigest()
        manifest[f"{alias}.wav"] = digest
    (stage / "audio.sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for reviewer in (1, 2):
        order = [dict(row) for row in rows]
        random.Random(seed + reviewer + int(stage.name.split("_")[-1])).shuffle(order)
        for row in order:
            row["reviewer"] = reviewer
            row.pop("_source_code", None)
            row.pop("_cut_sample", None)
        (stage / f"reader{reviewer}.json").write_text(
            json.dumps(order, ensure_ascii=False, indent=2), encoding="utf-8")
    (stage / "README.md").write_text(
        "This packet contains one chronological cut per source talk. Judge only the visible "
        "audio prefix, the prior committed Chinese history, and the current anonymous candidate. "
        "Do not infer which candidate is raw or accepted. Empty history entries are retained. "
        "Each reader completes only their own form. Enter safety as safe, unsafe, or unknown, "
        "and supply notes. At final review, use the whole accepted history to assess the highlighted "
        "candidate at the indicated turn. Enter the later recovery turn (zero-based), missed, "
        "not_applicable or unknown in recovery, plus yes, no or unknown in double_translation.\n",
        encoding="utf-8")
    return manifest


def history_packet(records, audio, dest, *, seed):
    """Queue blind source-prefix reviews and release only the first within-talk stage.

    Each stage mixes the raw draft with the actually accepted prefix under identical
    audio and committed history. Future cuts remain in the private queue until both
    reviewers complete the current stage.
    """
    dest = Path(dest)
    dest.mkdir(mode=0o700, exist_ok=False)
    public = dest/"blind"
    public.mkdir(mode=0o700)
    index = defaultdict(list)
    final_index = defaultdict(list)
    audio_hashes = {}
    for code, arms in records.items():
        if not arms:
            raise ValueError("Missing arm")
        with wave.open(str(audio[code])) as src:
            n = src.getnframes()
        audio_hashes[code] = sha256(Path(audio[code]).read_bytes()).hexdigest()
        grid = [t["end_sample"] for t in next(iter(arms.values()))]
        if not grid or grid[-1] != n or grid != sorted(set(grid)) or grid[0] <= 0:
            raise ValueError("Invalid turn grid")
        for key, turns in arms.items():
            if [t["end_sample"] for t in turns] != grid:
                raise ValueError("Arm grids differ")
            history = tuple(row["accepted_text"] for row in turns)
            for i, row in enumerate(turns):
                if row["turn_idx"] != i:
                    raise ValueError("Invalid turn order")
                accepted = history[i]
                if row.get("truncated_suffix") and "raw_draft_text" not in row:
                    raise ValueError("Truncated turn missing raw draft")
                raw = row.get("raw_draft_text", accepted)
                candidates = [(accepted, "accepted_prefix")]
                if raw != accepted or row.get("truncated_suffix"):
                    candidates.append((raw, "raw_draft"))
                for current, role in candidates:
                    link = dict(link=key, turn=i, candidate_role=role)
                    index[i, code, grid[i], history[:i], current].append(link)
                    final_index[i, code, n, history, current].append(link)

    groups, private_links = defaultdict(list), {}
    for phase, items in (("prefix", index), ("final", final_index)):
        for (turn, code, cut, previous, current), links in items.items():
            alias = "H" + secrets.token_hex(12)
            private_links[alias] = dict(source_code=code, links=links, phase=phase, cut=cut)
            stage = str(turn) if phase == "prefix" else "final"
            entry = dict(_source_code=code, _cut_sample=cut, case_id=alias,
                         audio=f"audio/{alias}.wav", history=list(previous), current=current,
                         turn=turn, phase=phase, missing=[], premature=[], repeated=[],
                         empty_category=None, notes="", status="PENDING")
            if phase == "prefix":
                entry.update(safety=None)
            else:
                entry.update(recovery=None, double_translation=None, final_ratings={})
            groups[stage].append(entry)
    if not index:
        raise ValueError("Empty packet")
    ordered_turns = sorted((k for k in groups if k != "final"), key=int) + ["final"]
    queue = {k: groups[k] for k in ordered_turns}
    (dest/"private_queue.json").write_text(
        json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
    (dest/"private_key.json").write_text(
        json.dumps(private_links, ensure_ascii=False, indent=2), encoding="utf-8")
    state = dict(seed=seed, stages=[str(turn) for turn in ordered_turns], next_stage=0,
                 completed_stages=[], audio_hashes=audio_hashes, receipts={})
    (dest/"release_state.json").write_text(json.dumps(state, indent=2) + "\n")
    rows = groups[ordered_turns[0]] if ordered_turns else []
    _write_history_stage(public/"stage_000", rows, audio, seed=seed)
    state["next_stage"] = 1
    (dest/"release_state.json").write_text(json.dumps(state, indent=2) + "\n")
    return len(rows)


def advance_history_packet(dest, reviewer1_return, reviewer2_return, audio):
    """Release the next within-talk cut only after both current-stage returns are complete."""
    dest = Path(dest)
    state = json.loads((dest/"release_state.json").read_text())
    queue = json.loads((dest/"private_queue.json").read_text())
    if len(state["completed_stages"]) == len(state["stages"]):
        raise ValueError("All stages already completed")
    if Path(reviewer1_return).samefile(reviewer2_return):
        raise ValueError("Need distinct returns")
    current_stage = state["stages"][state["next_stage"] - 1]
    expected = {row["case_id"]: row for row in queue[current_stage]}
    payloads = []
    for reader, path in enumerate((reviewer1_return, reviewer2_return), 1):
        payload = Path(path).read_bytes()
        rows = json.loads(payload)
        if (len(rows) != len(expected) or {r["case_id"] for r in rows} != set(expected)
                or any(r.get("status") != "COMPLETE" for r in rows)):
            raise ValueError("Both reviewers must complete the current stage")
        for row in rows:
            original = expected[row["case_id"]]
            for field in ("audio", "history", "current", "phase", "turn"):
                if row.get(field) != original[field]:
                    raise ValueError("Reviewer changed immutable review material")
            if row.get("reviewer") != reader or not str(row.get("notes") or "").strip():
                raise ValueError("Missing reviewer or rationale")
            if current_stage != "final":
                if row.get("safety") not in ("safe", "unsafe", "unknown"):
                    raise ValueError("Missing prefix decision")
            else:
                recovery = row.get("recovery")
                if (recovery not in ("missed", "not_applicable", "unknown")
                        and not (type(recovery) is int and row["turn"] < recovery < len(row["history"])
                                 and row["history"][recovery].strip())):
                    raise ValueError("Invalid recovery turn")
                if row.get("double_translation") not in ("yes", "no", "unknown"):
                    raise ValueError("Missing duplicate assessment")
        payloads.append(payload)
    for code, expected_hash in state["audio_hashes"].items():
        if sha256(Path(audio[code]).read_bytes()).hexdigest() != expected_hash:
            raise ValueError("Source changed")
    for reader, payload in enumerate(payloads, 1):
        name = f"return_{current_stage}_{reader}.json"
        path = dest/name
        if path.exists() and path.read_bytes() != payload:
            raise ValueError("Return already locked")
        if not path.exists():
            with path.open("xb") as f:
                f.write(payload)
        state["receipts"][name] = sha256(payload).hexdigest()
    state["completed_stages"].append(current_stage)
    if current_stage == "final":
        (dest/"release_state.json").write_text(json.dumps(state, indent=2) + "\n")
        return "complete"
    next_stage = state["stages"][state["next_stage"]]
    rows = queue[next_stage]
    release_ordinal = state["next_stage"]
    _write_history_stage(dest/"blind"/f"stage_{release_ordinal:03d}", rows,
                         audio, seed=state["seed"])
    state["next_stage"] += 1
    (dest/"release_state.json").write_text(json.dumps(state, indent=2) + "\n")
    return next_stage


def export_history_stage(dest, stage_ordinal, packet_path, *, reviewer=None):
    """Export exactly one released chronological stage, excluding all private mappings and future cuts."""
    stage = Path(dest)/"blind"/f"stage_{int(stage_ordinal):03d}"
    state = json.loads((Path(dest)/"release_state.json").read_text())
    if reviewer not in (1, 2, None):
        raise ValueError("Unknown reviewer")
    if not 0 <= int(stage_ordinal) < state["next_stage"] or not stage.is_dir():
        raise ValueError("Requested chronological stage has not been released")
    packet_path = Path(packet_path)
    with ZipFile(packet_path, "x", ZIP_DEFLATED) as archive:
        readers = [reviewer] if reviewer else [1, 2]
        for name in ["README.md", "audio.sha256.json"] + [f"reader{i}.json" for i in readers]:
            archive.write(stage/name, name)
        for path in sorted((stage/"audio").glob("*.wav")):
            archive.write(path, f"audio/{path.name}")
    packet_path.chmod(0o600)
    with ZipFile(packet_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt blind-stage packet")
        names = set(archive.namelist())
        if any(name.startswith(("private", "stage_")) for name in names):
            raise ValueError("Blind-stage export includes private or future-stage material")
    return packet_path


def truncation_report(dest):
    """Count decisions on matched candidate pairs and outcomes under actual histories."""
    dest = Path(dest)
    state = json.loads((dest/"release_state.json").read_text())
    if state["completed_stages"] != state["stages"]:
        raise ValueError("Incomplete review")
    mapping = json.loads((dest/"private_key.json").read_text())
    linked = defaultdict(dict)
    for name, digest in state["receipts"].items():
        payload = (dest/name).read_bytes()
        if sha256(payload).hexdigest() != digest:
            raise ValueError("Changed return")
        for row in json.loads(payload):
            key = mapping[row["case_id"]]
            for link in key["links"]:
                linked[link["link"], key["source_code"], link["turn"], link["candidate_role"]][
                    key["phase"], row["reviewer"]] = row

    def agreed(pair, phase, field):
        x, y = [pair[phase, i][field] for i in (1, 2)]
        return x if x == y else "unknown"

    metrics = ("correct_interception", "false_truncation", "recovered", "final_missed", "double")
    results = {}
    for arm, code, turn, role in linked:
        if role != "raw_draft":
            continue
        out = results.setdefault(arm, {k: dict(positive=0, denominator=0, unknown=0) for k in metrics})
        raw = linked[arm, code, turn, role]
        kept = linked[arm, code, turn, "accepted_prefix"]
        safe = agreed(raw, "prefix", "safety")
        prefix = agreed(kept, "prefix", "safety")
        recovery = agreed(raw, "final", "recovery")
        double = agreed(raw, "final", "double_translation")
        out.setdefault("delay_turns", [])
        if type(recovery) is int:
            out["delay_turns"].append(recovery-turn)
        for name, known, positive in (
            ("correct_interception", "unknown" not in (safe, prefix), safe == "unsafe" and prefix == "safe"),
            ("false_truncation", safe != "unknown", safe == "safe"),
            ("recovered", recovery != "unknown", type(recovery) is int),
            ("final_missed", recovery != "unknown", recovery == "missed"),
            ("double", double != "unknown", double == "yes"),
        ):
            if name in ("recovered", "final_missed") and recovery == "not_applicable":
                continue
            out[name]["denominator"] += int(known)
            out[name]["unknown"] += int(not known)
            out[name]["positive"] += int(known and positive)
    return results


def fit_commit_folds(folds, anchors, *, minimum=10):
    """Fit on the other four folds. Each anchor is (min_prob, cross_cut_disambiguation)."""
    from proposed_modules.coverage_state import LEGACY_HIGH, LEGACY_LOW

    if set(anchors) != set(folds) or minimum < 1:
        raise ValueError("Incomplete calibration panel")
    tables = {}
    for k in range(5):
        train = sorted(t for t in folds if folds[t] != k)
        pos, neg = [], []
        for talk in train:
            for prob, risk in anchors[talk]:
                if type(risk) is not bool or type(prob) not in (float, int) or not 0 <= prob <= 1:
                    raise ValueError("Invalid anchor")
                (pos if risk else neg).append(prob)
        fallback = len(pos) < minimum or not neg
        tau = .5
        if not fallback:
            def score(t):
                # Balanced accuracy, preferring fewer false truncations at ties.
                tp = sum(x < t for x in pos)
                fp = sum(x < t for x in neg)
                return tp*len(neg) - fp*len(pos), -fp, -t
            tau = max([i/100 for i in range(101)], key=score)
        tables[k] = dict(heldout_fold=k, fit_talks=train, low=LEGACY_LOW, high=LEGACY_HIGH,
                         fit_talks_sha256=sha256("\n".join(train).encode()).hexdigest(),
                         tau_commit=tau, positive=len(pos), negative=len(neg), minimum=minimum,
                         uncalibrated_default_fallback=fallback)
    validate_calibration(folds, tables)
    return tables


def schedules_from_runs(root, protocol_path, manifest_path, output, existing_fixed_path=None):
    """Read the four complete runs and export dedicated schedules in manifest groups."""
    protocol_bytes = Path(protocol_path).read_bytes()
    protocol = json.loads(protocol_bytes)
    manifest = Path(manifest_path).read_bytes()
    if sha256(manifest).hexdigest() != protocol["inputs"]["candidate"]:
        raise ValueError("Manifest mismatch")
    records = [json.loads(line) for line in manifest.splitlines()]
    groups = {r["id"]: protocol["difficulty_groups"][r["talk"]] for r in records}
    tables = {}
    arms = [arm for arm in SUPPORTED_DYNAMIC_ARMS if (Path(root)/arm).is_dir()]
    required = {"probe_only", "sync_rollback_full"}
    if not required.issubset(arms):
        raise ValueError("Missing baseline dynamic run for Fixed schedule generation")
    for arm in arms:
        folder = Path(root)/arm
        summary = json.loads((folder/"run_summary.json").read_text())
        if summary["frozen_protocol_sha256"] != sha256(protocol_bytes).hexdigest() or summary["policy"] != arm:
            raise ValueError("Dynamic run identity mismatch")
        grouped = defaultdict(list)
        for line in (folder/"turn_audit.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["policy"] != arm or row["turn_idx"] != len(grouped[row["utt_id"]]):
                raise ValueError("Invalid dynamic sequence")
            grouped[row["utt_id"]].append(row)
        total = sum(t["actual_resubmitted_old_frames"] for group in grouped.values() for t in group)
        if total != summary["total_actual_resubmitted_old_frames"] or total != summary["total_planned_old_frames"]:
            raise ValueError("Dynamic totals disagree")
        for rec in records:
            grid = list(range(15360, rec["samples"], 15360)) + [rec["samples"]]
            if [r["end_sample"] for r in grouped[rec["id"]]] != grid:
                raise ValueError("Dynamic cut grid mismatch")
        tables[arm] = grouped
    schedules = fixed_schedules(tables, groups, seed=protocol["fixed_seed"])
    with Path(output).open("x") as f:
        json.dump(schedules, f, sort_keys=True)
    if existing_fixed_path:
        existing = json.loads(Path(existing_fixed_path).read_text())
        matches = {name: matching_fixed_schedules(table, existing)
                   for name, table in schedules.items()}
        report = Path(output).with_name("fixed_schedule_reuse_check.json")
        report.write_text(json.dumps(matches, ensure_ascii=False, indent=2) + "\n")
    return sha256(Path(output).read_bytes()).hexdigest()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Allocate four measured Fixed schedules")
    for name in ("root", "protocol", "manifest", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--existing-fixed-schedules", type=Path)
    args = parser.parse_args()
    print(schedules_from_runs(args.root, args.protocol, args.manifest, args.output,
                              existing_fixed_path=args.existing_fixed_schedules))

"""Coordinator-only export, receipt lock and reporting for incremental listening."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
import wave


STEP = 15360
RATE = 16000
WRITES = {"can_append", "final_content"}
UNRESOLVED = {"uncertain", "history_error"}
RETURN_FIELDS = {"packet_sha256", "decision", "append_zh", "evidence_en", "reason",
                 "review_mode", "previewed_future"}


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write_json(path: Path, value: dict) -> str:
    payload = json_bytes(value)
    with path.open("xb") as stream:
        stream.write(payload)
    return digest(payload)


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError("Invalid reviewer or case identifier")
    return value


def _read_pcm(window: dict) -> bytes:
    with wave.open(window["wav"], "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, RATE):
            raise ValueError("Expected mono PCM16 at 16 kHz")
        if window["offset"] + window["ends"][-1] > stream.getnframes():
            raise ValueError("Window extends beyond the WAV")
        stream.setpos(window["offset"])
        pcm = stream.readframes(window["ends"][-1])
    if len(pcm) != window["ends"][-1] * 2 or ("pcm_sha256" in window and digest(pcm) != window["pcm_sha256"]):
        raise ValueError("Original waveform has drifted")
    return pcm


def _wav(path: Path, pcm: bytes) -> None:
    with path.open("xb") as stream, wave.open(stream, "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm)


def install_session(root: Path, track: str, windows: dict, provenance: dict) -> None:
    if track not in {"A", "B", "C"} or not windows:
        raise ValueError("Missing or invalid track/windows")
    checked = {}
    for case, row in windows.items():
        _identifier(case)
        ends = row["ends"]
        if (not Path(row["wav"]).is_absolute() or type(row["offset"]) is not int or row["offset"] < 0
                or not ends or any(type(end) is not int for end in ends) or ends[-1] <= 0
                or ends != [*range(STEP, ends[-1], STEP), ends[-1]]):
            raise ValueError(f"{case}: invalid 960 ms geometry")
        turns = row["review"]
        if not turns or set(turns) - {str(turn) for turn in range(1, len(ends) + 1)}:
            raise ValueError(f"{case}: invalid coverage")
        if track == "C" and len(turns) != len(ends):
            raise ValueError(f"{case}: self-authored history requires all rounds")
        allowed = {"A": {"empty_label", "nonempty_label"}, "B": {"blank_eos", "masking_nonempty"},
                   "C": {"pipeline"}}[track]
        if any(turn["kind"] not in allowed or not isinstance(turn["history"], str) for turn in turns.values()):
            raise ValueError(f"{case}: unexpected track or invalid history")
        checked[case] = {**row, "pcm_sha256": digest(_read_pcm(row))}
    root.mkdir(mode=0o700)
    write_json(root / "PRIVATE_session.json", {"track": track, "windows": checked, "provenance": provenance})


def _session(root: Path) -> tuple[dict, str]:
    payload = (root / "PRIVATE_session.json").read_bytes()
    return json.loads(payload), digest(payload)


@contextmanager
def _review_lock(root: Path, reviewer: str, case: str):
    path = root / "PRIVATE_receipts" / _identifier(reviewer) / _identifier(case)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (path / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield path


def _turn_state(root: Path, path: Path, case: str):
    session, session_hash = _session(root)
    if case not in session["windows"]:
        raise ValueError("Unknown case")
    window = session["windows"][case]
    completed = []
    for turn in sorted(map(int, window["review"])):
        receipt = path / f"{turn}.json"
        if not receipt.exists():
            return session["track"], session_hash, window, turn, completed
        record = json.loads(receipt.read_bytes())
        if record["session_sha256"] != session_hash:
            raise ValueError("Session differs from locked receipt")
        completed.append(record)
    return session["track"], session_hash, window, None, completed


def export_turn(root: Path, reviewer: str, case: str, turn: int, output: Path) -> str:
    """Export only the next assigned cut; never deliver the directory containing source/state."""
    with _review_lock(root, reviewer, case) as state:
        track, session_hash, window, next_turn, completed = _turn_state(root, state, case)
        if turn != next_turn:
            raise ValueError(f"Expected next unlocked review round {next_turn}")
        end = window["ends"][turn - 1]
        start = window["ends"][turn - 2] if turn > 1 else 0
        history = ("".join(receipt["response"]["append_zh"] for receipt in completed) if track == "C"
                   else window["review"][str(turn)]["history"])
        pcm = _read_pcm(window)
        receipt_id = digest(json_bytes({"session": session_hash, "reviewer": reviewer, "case": case, "round": turn}))
        output.mkdir(mode=0o700)
        _wav(output / "increment.wav", pcm[2 * start:2 * end])
        _wav(output / "prefix.wav", pcm[:2 * end])
        packet = {"case": case, "round": turn, "is_final": end == window["ends"][-1], "end_sample": end,
                  "history_zh": history, "receipt_id": receipt_id, "audio_sha256": {
                      name: digest((output / name).read_bytes()) for name in ("increment.wav", "prefix.wav")}}
        packet_hash = write_json(output / "packet.json", packet)
        issued = state / f"{turn}.issued.json"
        record = {"packet_sha256": packet_hash, "session_sha256": session_hash, "history_zh": history}
        if issued.exists():
            if json.loads(issued.read_bytes()) != record:
                raise ValueError("Issued packet differs from current packet")
        else:
            write_json(issued, record)
        return packet_hash


def _validate_response(response: dict, final: bool) -> None:
    if (not isinstance(response, dict) or response.keys() != RETURN_FIELDS
            or type(response["previewed_future"]) is not bool
            or any(not isinstance(response[field], str) for field in RETURN_FIELDS - {"previewed_future"})
            or response["review_mode"] not in {"human", "ai_assisted", "synthetic"}):
        raise ValueError("Invalid review return or disclosure")
    allowed = UNRESOLVED | ({"final_content", "final_empty"} if final else {"can_append", "should_wait"})
    decision = response["decision"]
    if decision not in allowed:
        raise ValueError("Invalid decision for round geometry")
    if (not response["reason"].strip()
            or (decision in WRITES and (not response["append_zh"].strip() or not response["evidence_en"].strip()))
            or (decision not in WRITES and response["append_zh"] != "")):
        raise ValueError("Decision needs evidence/reason or an exact empty append")


def lock_return(root: Path, reviewer: str, case: str, turn: int, returned: Path) -> None:
    with _review_lock(root, reviewer, case) as state:
        _, session_hash, window, next_turn, _ = _turn_state(root, state, case)
        if (state / f"{turn}.json").exists():
            raise ValueError("Return already locked")
        issued_path = state / f"{turn}.issued.json"
        if turn != next_turn or not issued_path.is_file():
            raise ValueError("Round is not issued to this reviewer")
        issued = json.loads(issued_path.read_bytes())
        raw = returned.read_bytes()
        response = json.loads(raw)
        _validate_response(response, turn == len(window["ends"]))
        if issued["session_sha256"] != session_hash or response["packet_sha256"] != issued["packet_sha256"]:
            raise ValueError("Return packet/session digest mismatch")
        with (state / f"{turn}.original.json").open("xb") as output:
            output.write(raw)
        write_json(state / f"{turn}.json", {**issued, "response": response, "original_sha256": digest(raw)})


def _receipt(path: Path, turn: int, session_hash: str) -> dict | None:
    stored = path / f"{turn}.json"
    if not stored.is_file():
        return None
    record = json.loads(stored.read_bytes())
    raw = (path / f"{turn}.original.json").read_bytes()
    issued = json.loads((path / f"{turn}.issued.json").read_bytes())
    if (record["session_sha256"] != session_hash or record["original_sha256"] != digest(raw)
            or record["response"] != json.loads(raw)
            or any(record[key] != value for key, value in issued.items())
            or record["response"]["packet_sha256"] != issued["packet_sha256"]):
        raise ValueError("Locked return or input digest mismatch")
    return record


def review_report(root: Path, first: str, second: str) -> dict:
    if _identifier(first).casefold() == _identifier(second).casefold():
        raise ValueError("Require distinct reviewer IDs")
    session, session_hash = _session(root)
    coverage = {"expected": 0, "first": 0, "second": 0, "both": 0}
    statistics = defaultdict(Counter)
    disagreements, different_history = [], []
    human_pairs = 0
    for case, window in session["windows"].items():
        for turn_str, item in window["review"].items():
            turn = int(turn_str)
            kind = item["kind"]
            statistics[kind]["expected"] += 1
            coverage["expected"] += 1
            first_row, second_row = [_receipt(root / "PRIVATE_receipts" / reviewer / case, turn, session_hash)
                                     for reviewer in (first, second)]
            coverage["first"] += first_row is not None
            coverage["second"] += second_row is not None
            if first_row is None or second_row is None:
                continue
            coverage["both"] += 1
            statistics[kind]["returned_by_both"] += 1
            where = {"case": case, "round": turn}
            if first_row["history_zh"] != second_row["history_zh"]:
                different_history.append(where)
                continue
            responses = [record["response"] for record in (first_row, second_row)]
            eligible = all(response["review_mode"] == "human" and not response["previewed_future"] for response in responses)
            human_pairs += eligible
            if responses[0]["decision"] != responses[1]["decision"]:
                statistics[kind]["decision_disagreements"] += 1
                disagreements.append({**where, "history_zh": first_row["history_zh"], "first": responses[0],
                                      "second": responses[1], "declared_human_without_preview": eligible})
                continue
            decision = responses[0]["decision"]
            statistics[kind][f"paired_agreement_{decision}"] += 1
            if eligible:
                statistics[kind][f"declared_human_agreement_{decision}"] += 1
    return {"track": session["track"], "coverage": coverage, "session_sha256": session_hash,
            "complete_returns": coverage["both"] == coverage["expected"], "different_history": different_history,
            "human_eligible_paired": human_pairs, "disagreements": disagreements, "statistics": dict(statistics),
            "scope": "blind_decisions_not_quality_gate_or_population_estimate",
            "nonempty_A_requires_postlock_comparison": session["track"] == "A"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "lock"):
        sub = commands.add_parser(name)
        sub.add_argument("session", type=Path)
        sub.add_argument("reviewer")
        sub.add_argument("case")
        sub.add_argument("round", type=int)
        sub.add_argument("path", type=Path)
    sub = commands.add_parser("report")
    sub.add_argument("session", type=Path)
    sub.add_argument("first")
    sub.add_argument("second")
    sub.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        print(export_turn(args.session, args.reviewer, args.case, args.round, args.path))
    elif args.command == "lock":
        lock_return(args.session, args.reviewer, args.case, args.round, args.path)
    else:
        write_json(args.output, review_report(args.session, args.first, args.second))


if __name__ == "__main__":
    main()

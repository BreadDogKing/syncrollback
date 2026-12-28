"""Verify the public ledger, or regenerate it from the two pinned private log roots."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = {"no_retain": "Defer", **{p+"sync_rollback_v"+str(i): p+"V"+str(i)
        for p in ("", "Fixed@") for i in range(1, 4)}}
# Executor's source-aligned text annotations. These are judgments, not model predictions.
PROGRESS = {
    "C001": [0, 1, 2, 9, 11, 12],
    "D002": [0, 2, 7, 8],
    "C025": [0, 1, 2, 3, 13, 15, 18],
    "C025-fixed": [0, 1, 2, 3, 4, 9, 14, 16, 18],
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    assert sha(raw) == expected, path.name
    return [json.loads(s) for s in raw.splitlines()]


def history(turns):
    keys = ("turn_idx", "end_sample", "llm_draft_start_sample", "actual_resubmitted_old_frames",
            "raw_draft_ids", "accepted_ids", "keep_audio_frames", "R_frames", "stop_reason")
    return sha(json.dumps([[t[k] for k in keys] for t in turns], separators=(",", ":")).encode())


def gap(times, end):
    clock = [0, *times, end]
    return max(b-a for a, b in zip(clock, clock[1:]))


def extract(run, prior, key_path):
    pins = json.loads((HERE/"fingerprints.json").read_bytes())["r3"]
    old = json.loads((HERE.parent/"en_zh_defer40_20261228_r1/hashes.json").read_bytes())
    key = json.loads(key_path.read_bytes())
    cases = {key[k]["candidate_id"]: k for k in PROGRESS if k != "C025-fixed"}
    assert pins["candidate"] == old["r1/candidate.jsonl"]
    manifest = checked(run/"candidate.jsonl", pins["candidate"])
    assert len(manifest) == 40
    all_rows = []
    for arm, label in ARMS.items():
        name = f"npu_run/{arm}/turn_audit.jsonl"
        now = checked(run/name, pins["decode"][arm]["turn_audit.jsonl"])
        ref = checked(prior/name, old["r1/"+name])
        assert len(now) == len(ref) == 365
        for item in manifest:
            seq, control = [[t for t in rows if t["utt_id"] == item["id"]] for rows in (now, ref)]
            assert len(seq) == len(control) == (item["samples"]-1)//15360+1
            hits = [j for j,t in enumerate(seq) if t["initial_stop_overridden"]]
            if not hits:
                continue
            case = cases[item["id"]]
            fixed = case == "C025" and label.startswith("Fixed@")
            progress = list(PROGRESS["C025-fixed" if fixed else case])
            if fixed and label == "Fixed@V2":
                progress.append(20)
            if case == "C001" and label == "Fixed@V3":
                progress.append(10)
                progress.sort()
            end = int(seq[-1]["chunk_end_ms"])
            def times(indices):
                return [int(seq[i]["chunk_end_ms"]) for i in indices]
            words = [i for i,t in enumerate(seq) if any(c.isalnum() for c in t["accepted_text"])]
            assert set(progress) <= set(words)
            assert seq[-1]["is_final_turn"] and seq[-1]["R_frames"] == 0
            assert [t["actual_resubmitted_old_frames"] for t in seq] == [0]+[t["R_frames"] for t in seq[:-1]]
            assert all(t["llm_draft_start_sample"] == i*15360-320*t["actual_resubmitted_old_frames"]
                       for i,t in enumerate(seq))
            for j in hits:
                t, b = seq[j], control[j]
                assert t["turn_idx"] == b["turn_idx"] == j and not t["is_final_turn"]
                assert t["recovery_enabled"] and t["recent_active_frames"] >= 8 and t["empty_streak_before"] >= 4
                assert t["raw_draft_ids"] == t["accepted_ids"] and not t["truncated_suffix"]
                assert t["end_sample"] == b["end_sample"] == (j+1)*15360
                h, h0 = history(seq[:j]), history(control[:j])
                same = h == h0 and t["llm_draft_start_sample"] == b["llm_draft_start_sample"]
                assert same == (j == hits[0])
                if same:
                    assert b["immediate_eos_wait"] and t["first_step_stop_prob"] == b["first_step_stop_prob"]
                if fixed and j == 14:
                    assert t["accepted_text"].startswith(seq[9]["accepted_text"][:-1])
                cls = ("有据新增" if case != "C025" else "重复音译" if not fixed else
                       "错音译兼新增" if j == 9 else "复述兼新增")
                first_error = hits[0] if case == "C025" else 10 if case == "D002" else "unknown"
                all_rows.append(dict(case=case, arm=label, t=j, source_ms=int(t["chunk_end_ms"]),
                    start_sample=t["llm_draft_start_sample"], end_sample=t["end_sample"],
                    history_sha256=h, control_history_sha256=h0, same_history=int(same),
                    active_frames=t["recent_active_frames"], first_step_stop_prob=t["first_step_stop_prob"],
                    candidate_rank="unknown", candidate_probability="unknown",
                    draft_class=cls, submitted_class=cls, truncated_tokens=len(t["truncated_suffix"]),
                    new_supported=int(j in progress), repeated_sound=int(case=="C025"),
                    repeats_previous=int(fixed and j==14), new_error=int(case=="C025" and j==hits[0]),
                    received=t["actual_resubmitted_old_frames"], kv_frames=t["keep_audio_frames"],
                    R=t["R_frames"], next_received=seq[j+1]["actual_resubmitted_old_frames"],
                    final_t=len(seq)-1, final_received=seq[-1]["actual_resubmitted_old_frames"],
                    final_R=seq[-1]["R_frames"], drained_empty=seq[-1]["drained_empty_frames"],
                    first_error_t=first_error, first_progress_t=min(i for i in progress if i>=hits[0]),
                    progress_turns=" ".join(map(str,progress)), end_ms=end,
                    no_word_tail_ms=end-times(words)[-1], max_no_word_ms=gap(times(words),end),
                    no_progress_tail_ms=end-times(progress)[-1], max_no_progress_ms=gap(times(progress),end)))
    return sorted(all_rows,key=lambda r:(r["case"],r["arm"],r["t"]))


def verify(rows):
    assert len(rows) == len({(x["case"],x["arm"],x["t"]) for x in rows}) == 13
    assert len({x["arm"] for x in rows}) == 7
    assert sum(int(x["same_history"]) for x in rows) == 11
    assert sum(int(x["new_supported"]) for x in rows) == 11
    assert Counter(r["submitted_class"] for r in rows) == {
        "重复音译": 2, "有据新增": 7, "错音译兼新增": 2, "复述兼新增": 2}
    assert max(int(r["max_no_progress_ms"]) for r in rows) == 9600
    assert len({(x["case"],x["arm"]) for x in rows}) == 11
    assert Counter(x["case"] for x in rows) == {"C001":3, "D002":4, "C025":6}
    for r in rows:
        assert int(r["R"]) == int(r["next_received"]) and int(r["final_R"]) == 0
        assert int(r["end_sample"]) == int(r["source_ms"])*16
        assert int(r["active_frames"]) >= 8 and 0 <= float(r["first_step_stop_prob"]) <= .50
        assert (int(r["end_sample"])-int(r["start_sample"])) == 320*(int(r["received"])+48)
        assert int(r["kv_frames"])+int(r["R"]) == int(r["received"])+48
        assert int(r["same_history"]) == (r["history_sha256"] == r["control_history_sha256"])
        assert r["candidate_rank"] == r["candidate_probability"] == "unknown"
        assert int(r["truncated_tokens"]) == 0 and r["draft_class"] == r["submitted_class"]
        clock = [min((int(i)+1)*960,int(r["end_ms"])) for i in r["progress_turns"].split()]
        assert gap(clock,int(r["end_ms"])) == int(r["max_no_progress_ms"])
        assert int(r["end_ms"])-clock[-1] == int(r["no_progress_tail_ms"])
    print(Counter(r["submitted_class"] for r in rows))
    print("new_supported",sum(int(r["new_supported"]) for r in rows),
          "matched",sum(int(r["same_history"]) for r in rows),
          "max_no_progress_ms",max(int(r["max_no_progress_ms"]) for r in rows))


if __name__ == "__main__":
    path = HERE/"overrides.csv"
    if len(sys.argv) > 1:
        rows = extract(*map(Path,sys.argv[1:4]))
        verify(rows)
        with Path(sys.argv[4]).open("x",encoding="utf-8",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        pins = json.loads((HERE/"fingerprints.json").read_bytes())["published_summary"]
        assert sha(path.read_bytes()) == pins[path.name]
        with path.open(encoding="utf-8") as stream:
            verify(list(csv.DictReader(stream)))

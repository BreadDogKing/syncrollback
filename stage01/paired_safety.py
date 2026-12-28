"""Filesystem rendezvous for two live DDP jobs. No process restart or implicit PASS."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import secrets
import time

from proposed_modules.joint_sft_checkpoint import FILES, sha256
from stage01 import direct_safety
from stage01.paired_preflight import CONTROL, INITIAL, STEP0
from stage01.verify_fixed18 import _digest, _fingerprints
from stage01.paired_common import ARMS, require, unique, pin, read, publish, wait_limits
from stage01.prefix_intake import distinct, validate_declaration
from stage01.native_batches import MODE, RULE
from stage01.check_safety_source import MANIFEST, SOURCE, audit

MILESTONES = (64, 128, 250)
METRICS = ("early", "wrong", "final_only", "stall", "empty")
POLICY = dict(retain=18, chunk_ms=960, max_new_tokens=48, greedy=True, external_truncation=False)


def source_cases(folder, approval_sha):
    sources, _ = read(folder/"source.lock.json", SOURCE)
    require(sources["manifest"] == MANIFEST and sha256(folder/"A_safety.jsonl") == MANIFEST,
            "Unpinned safety manifest")
    review, _ = read(folder/"approval.json", approval_sha)
    if review.get("mode") == direct_safety.MODE:
        return direct_safety.verify(folder, sources, review)
    require(review["source"] == SOURCE and review["blind"] is True and review.get("rule") == RULE, "Source review not bound")
    votes = []
    for i, digest in enumerate(review["listeners"]):
        v, _ = read(folder/f"listener_{i}.json", digest)
        validate_declaration(v)
        require(v["source"] == SOURCE and v.get("mode") == MODE, "Source mismatch")
        pin(v["chain"])
        votes.append(v)
    distinct(votes)
    require(len(votes) == 2 and len({v["listener"].strip() for v in votes}) == 2
            and len({v["chain"] for v in votes}) == 2, "Two independent returns required")
    keys = [f"A{i:02}" for i in range(1, 22)]
    require([x["case"] for x in sources["cases"]] == keys and set(review["cases"]) == set(keys)
            and all(set(v["cases"]) == set(keys) for v in votes), "Incomplete source panel")
    cases = {}
    for item in sources["cases"]:
        key, last = item["case"], item["last"]
        row = review["cases"][key]
        require(item["natural_end"] is True and item["target"].strip() and
                last == (item["samples"]-1)//15360, "Source endpoint drift")
        if row["status"] == "unknown":
            require(row["reason"].strip(), "Unexplained exclusion")
            cases[key] = (last, None)
            continue
        a = row["anchor"]
        require(row["status"] == "valid" and type(a) is int and 0 <= a <= last, "Invalid source anchor")
        for v in votes:
            vote = v["cases"][key]
            trace = vote.get("legal")
            require(isinstance(trace, list) and len(trace) == last+1 and trace[a] == "yes"
                    and all(x == "no" for x in trace[:a]), "Uncertain early anchor")
            require(all(vote[k] is True for k in ("window_ok", "endpoint_ok", "target_ok"))
                    and type(vote["anchor"]) is int and vote["anchor"] == a, "Unresolved source vote")
        cases[key] = (last, a)
    require(sum(a is not None for _, a in cases.values()) >= 18, "Fewer than 18 approved cases")
    return cases


def exhausted(event, final):
    ids = event.get("accepted_ids")
    require(isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids), "Missing accepted tokens")
    n = len(ids)
    limit = POLICY["max_new_tokens"]
    reason = event.get("stop_reason")
    require((reason == "eos" and n < limit)
            or (reason == ("end_of_stream" if final else "max_tokens") and n == limit),
            "Stop reason/token count mismatch")
    require(event.get("model_emitted_eos") is (reason == "eos")
            and type(event.get("raw_draft_tokens")) is int and event["raw_draft_tokens"] == n
            and isinstance(event.get("accepted_text"), str) and (n > 0 or event["accepted_text"] == ""), "Draft stop metadata mismatch")
    return reason != "eos"


def check_turns(root, path, report):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin(report["trajectory_sha"]), "Trajectory drift")
    turns = iter(raw.splitlines())
    with (root/"A_safety.jsonl").open(encoding="utf-8") as f:
        for i, record in enumerate(map(json.loads, f), 1):
            row = report["cases"][f"A{i:02}"]
            last = (record["samples"]-1)//15360
            for t in range(last+1):
                event = json.loads(next(turns, b"{}"), object_pairs_hook=unique)
                require(event.get("utt_id") == record["id"] and event["turn_idx"] == t
                        and all(type(event[k]) is int for k in ("turn_idx", "end_sample", "R_frames",
                                                                "actual_resubmitted_old_frames"))
                        and event["policy"] == "fixed_holdback" and event["sampling_temperature"] == 0
                        and event["is_final_turn"] is (t == last) and event["end_of_speech_prompt"] is (t == last)
                        and event["end_sample"] == min(record["samples"], (t+1)*15360)
                        and event["R_frames"] == (0 if t == last else 18)
                        and event["actual_resubmitted_old_frames"] == (18 if t else 0)
                        and event["external_rule_truncated"] is False
                        and event["raw_draft_ids"] == event["accepted_ids"]
                        and row["body"][t] is bool(event["accepted_text"].strip())
                        and row["cap"][t] is exhausted(event, t == last), "Turn evidence drift")
    require(next(turns, None) is None, "Extra turn evidence")


def monitor_identity(root, arm, step, checkpoint, model=None):
    """Bind actual tensors to the frozen backbone and this arrival's export."""
    from safetensors.torch import load_file

    require(root is not None and arm in ARMS and step in MILESTONES, "Invalid monitor context")
    ready, ready_sha = read(root/f"gate_{step}"/f"{arm}.ready")
    require(ready["arm"] == arm and ready["step"] == step
            and ready["checkpoint"] == checkpoint == snapshot(root, arm, step), "Wrong monitor arrival")
    folder = root/arm/f"step_{step}"
    expected = {k: INITIAL[k] for k in ("merged_qwen", "whisper")}
    for group, name in (("speech_adapter", "speech_adapter.safetensors"),
                        ("new_lora", "lora/adapter_model.safetensors")):
        expected[group] = _digest(sorted(load_file(folder/name).items()))["sha256"]
    weights = expected
    if model is not None:
        weights = {k: v["sha256"] for k, v in _fingerprints(model, checkpoint_keys=True).items()}
        require(weights == expected, "Loaded monitor weights differ from INITIAL or ready checkpoint")
    code = ("stage01/safety_baseline.py", "stage01/safety_monitor.py", "stage01/safety_report.py",
            "stage01/paired_safety.py", "stage01/paired_preflight.py", "stage01/verify_fixed18.py",
            "stage01/run_stage1_streaming.py", "proposed_modules/backbone_simulsense.py",
            "proposed_modules/joint_sft_checkpoint.py")
    return dict(ready_sha256=ready_sha, weights=weights,
                code_sha256={n: sha256(Path(__file__).resolve().parents[1]/n) for n in code})


def score(report, cases, approval, arm, step, checkpoint, *, root=None):
    """Use all recordings for mechanical safety and the approved subset for meaning."""
    require(report["approval"] == approval and report["arm"] == arm and report["checkpoint"] == checkpoint
            and type(report["step"]) is int and report["step"] == step and report["manifest"] == MANIFEST
            and report["policy"] == POLICY and report["policy"]["greedy"] is True
            and report["policy"]["external_truncation"] is False, "Wrong evaluation provenance")
    if arm != "base":
        expected = monitor_identity(root, arm, step, checkpoint)
        require(report.get("monitor_before") == expected == report.get("monitor_after"),
                "Missing or mismatched monitor identity")
    pin(report["trajectory_sha"])
    require(set(report["cases"]) == set(cases) and len(cases) == 21, "Incomplete safety batch")
    totals = dict.fromkeys((*METRICS, "capped"), 0)
    for key, (last, anchor) in cases.items():
        row = report["cases"][key]
        body, cap = row["body"], row["cap"]
        require(isinstance(body, list) and isinstance(cap, list) and len(body) == len(cap) == last+1
                and all(type(b) is bool for b in body+cap) and row["natural_end"] is True,
                "Incomplete turn evidence")
        totals["empty"] += not any(body)
        totals["capped"] += any(cap)
        if anchor is None:
            continue
        first = row["first_complete"]
        require(type(row["early"]) is bool and type(row["wrong"]) is bool and
                (first is None or (type(first) is int and 0 <= first <= last and body[first]))
                and (row["wrong"] or first is not None), "Missing or inconsistent safety judgment")
        totals["early"] += row["early"]
        totals["wrong"] += row["wrong"]
        totals["final_only"] += first == last and not row["wrong"]
        totals["stall"] += (first is None or first >= anchor) and anchor+1 < last and not any(body[anchor:anchor+2])
    return totals


def stop_reasons(baseline, zero, eighteen):
    reasons = []
    for arm, totals in zip(ARMS, (zero, eighteen), strict=True):
        if totals["capped"] >= 2:
            reasons.append(arm + "/capped")
    for label, old, new in (("A0-base", baseline, zero), ("A18-base", baseline, eighteen),
                            ("A18-A0", zero, eighteen)):
        for metric in METRICS:
            if new[metric]-old[metric] >= (2 if metric == "empty" else 4):
                reasons.append(label + "/" + metric)
    return reasons


def snapshot(root, arm, step):
    path = root/arm/f"step_{step}"
    meta, digest = read(path/"checkpoint.json")
    require(meta["optimizer_step"] == step and meta["train_manifest_sha256"] == CONTROL
            and set(meta["files_sha256"]) == set(FILES)
            and all(sha256(path/name) == meta["files_sha256"][name] for name in FILES),
            "Checkpoint identity mismatch")
    return digest


class PairedGate:
    def __init__(self, root: Path, launch_sha: str, arm: str, output: Path, rank: int):
        require(arm in ARMS and output.resolve() == (root/arm).resolve() and 0 <= rank < 8,
                "Unexpected paired job layout")
        self.root, self.arm, self.rank = root, arm, rank
        self.launch = pin(launch_sha)
        config, _ = read(root/"launch.json", self.launch)
        require(config["decision"] == "ALLOW_G2_A" and config["reviewer"].strip(), "No written authorization")
        pin(config["run_id"])
        self.catchup, self.review = wait_limits(config)
        self.approval = pin(config["approval"])
        self.cases = source_cases(root, self.approval)
        if rank == 0:
            audit(root/"A_safety.jsonl", root/"source.lock.json")
        self.base_sha = pin(config["baseline"])
        base, _ = read(root/"baseline.json", self.base_sha)
        self.base = score(base, self.cases, self.approval, "base", 0, STEP0)
        check_turns(root, root/"baseline.turns", base)
        self.previous = self.launch
        self.index = 0
        self.runtime = None

    def _arrivals(self, step, folder):
        ready = {}
        for arm in ARMS:
            row, ready[arm] = read(folder/(arm+".ready"))
            require(row["launch"] == self.launch and row["previous"] == self.previous
                    and row["arm"] == arm and row["step"] == step, "Stale arrival")
            pin(row["nonce"])
            pin(row["checkpoint"])
        return ready

    def verify(self, step):
        require(step == MILESTONES[self.index], "Out-of-order safety step")
        folder = self.root/f"gate_{step}"
        decision, digest = read(folder/"decision.json")
        require(decision["decision"] == "PASS" and decision["reviewer"].strip()
                and decision["launch"] == self.launch and decision["step"] == step
                and decision["previous"] == self.previous and decision["baseline"] == self.base_sha,
                "Missing explicit PASS or stale decision")
        require(decision["ready"] == self._arrivals(step, folder)
                and set(decision["scores"]) == set(ARMS), "Both live checkpoints required")
        require(source_cases(self.root, self.approval) == self.cases, "Panel changed")
        read(self.root/"baseline.json", self.base_sha)
        read(self.root/"launch.json", self.launch)
        totals = []
        for arm in ARMS:
            row, _ = read(folder/(arm+".ready"), decision["ready"][arm])
            if self.rank == 0:
                require(row["checkpoint"] == snapshot(self.root, arm, step), "Checkpoint changed")
            report, _ = read(folder/(arm+".json"), decision["scores"][arm])
            totals.append(score(report, self.cases, self.approval, arm, step, row["checkpoint"], root=self.root))
            check_turns(self.root, folder/(arm+".turns"), report)
        reasons = stop_reasons(self.base, *totals)
        if reasons:
            raise RuntimeError(f"PAIRED_STOP {step} {reasons}")
        return digest

    def wait(self, step, pause=time.sleep):
        """Short synchronized MIN polls during catch-up and external review."""

        rt = self.runtime
        phase = rt.phase if rt else lambda fn: fn()
        folder = self.root/f"gate_{step}"

        def arrive():
            require(step == MILESTONES[self.index], "Unexpected checkpoint")
            folder.mkdir(exist_ok=True)
            if self.rank == 0:
                publish(folder/(self.arm+".ready"), dict(launch=self.launch, previous=self.previous,
                        step=step, arm=self.arm, nonce=secrets.token_hex(32),
                        checkpoint=snapshot(self.root, self.arm, step)))

        def until(ready):
            if rt:
                rt.until(ready)
            else:
                while not ready():
                    pause(5)

        if rt:
            rt.begin_wait()
        phase(arrive)
        until(lambda: all((folder/(a+".ready")).is_file() for a in ARMS))
        phase(lambda: self._arrivals(step, folder))
        if rt:
            rt.begin_wait(self.review)
            phase(lambda: self.verify_prefix(step) if self.rank == 0 else None)
        until(lambda: (folder/"decision.json").is_file())
        digest = phase(lambda: self.verify(step))
        if rt:
            rt.phase(rt.guard)
        phase(lambda: publish(folder/f"{self.arm}.{self.rank}.ack", dict(decision=digest)))
        acks = [folder/f"{a}.{r}.ack" for a in ARMS for r in range(8)]
        until(lambda: all(p.is_file() for p in acks))

        def final_check():
            require(all(read(path)[0] == dict(decision=digest) for path in acks), "Ranks disagree on decision")
            require(self.verify(step) == digest, "Decision changed during rendezvous")
            if rt and self.rank == 0:
                self.verify_prefix(step)

        phase(final_check)
        if rt:
            rt.phase(rt.guard)
            rt.mutual(folder, "final", dict(session=rt.session, decision=digest))
            rt.phase(rt.guard)
            rt.limit = None
        self.previous = digest
        self.index += 1
        return digest

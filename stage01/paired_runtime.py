"""One fixed collective schedule per arm. Unrecoverable transport faults need external supervision."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import time
from itertools import islice

import torch

from stage01.paired_common import ARMS, publish, read, require, pin

CATCHUP_SECONDS = 7200
REVIEW_SECONDS = 7200
STALE_SECONDS = 600
POLL_SECONDS = 15
EXPECTED = "49b952e860f9cb17dc84f2add3fc7028627e9c48a347a61d973dd2a0716b7e23"


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Residency:
    def __init__(self, gate, store, device):
        self.root, self.arm, self.rank = gate.root, gate.arm, gate.rank
        self.launch = gate.launch
        self.catchup = getattr(gate, "catchup", CATCHUP_SECONDS)
        self.store, self.device = store, device
        self.key = f"{self.arm}.{self.rank}"
        self.keys = [f"{a}.{r}" for a in ARMS for r in range(8)]
        self.paths = [self.root/(key+".live") for key in self.keys]
        self.mine = self.root/(self.key+".live")
        self.last = {}
        self.last_tick = self.limit = self.fault = None
        self.starting = True

    def begin_wait(self, seconds=None):
        self.limit = time.monotonic()+(self.catchup if seconds is None else seconds)

    def guard(self):
        require(self.limit is None or time.monotonic() < self.limit, "Paired wall-clock limit")
        require(not (self.root/"ABORT").exists(), "Paired abort")

    def check(self, force=False):
        self.guard()
        now = time.monotonic()
        if not force and self.last_tick is not None and now-self.last_tick < POLL_SECONDS:
            return
        os.utime(self.mine, None)
        self.last_tick = now
        for path in self.paths:
            if not path.is_file():
                require(self.starting and path not in self.last, "Lost rank")
                continue
            stamp = path.stat().st_mtime_ns
            old, since = self.last.get(path, (None, now))
            if stamp != old:
                self.last[path] = (stamp, now)
            else:
                require(now-since < STALE_SECONDS, "Stale rank")

    def reduce(self, pair):
        flag = torch.tensor(pair, dtype=torch.int32, device=self.device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        return flag.tolist()

    def phase(self, action, *, polling=False, heartbeat=True):
        """Latch local faults, including failures *after* action, before the common MIN."""
        result = None
        ready = 0
        try:
            if self.fault is None:
                if heartbeat:
                    self.check(force=polling)
                else:
                    self.guard()
                if polling:
                    self.store.set("safety/"+self.key, str(time.monotonic_ns()))
                result = action()
                self.guard()
                ready = int(bool(result)) if polling else 1
        except Exception as exc:
            self.fault = exc
        all_ready, healthy = self.reduce([ready, int(self.fault is None)])
        if not healthy:
            try:
                publish(self.root/"ABORT", dict(rank=self.key, launch=self.launch))
            except OSError:
                pass
            raise RuntimeError(f"Paired phase failed on {self.key}: {self.fault or 'peer fault'}") from self.fault
        return bool(all_ready) if polling else result

    def until(self, ready):
        while not self.phase(ready, polling=True):
            time.sleep(POLL_SECONDS)

    def mutual(self, folder, tag, value):
        """Publish only after a healthy arm-wide vote. Require all 16 matching proofs."""
        payload = dict(launch=self.launch, phase=tag, value=value)
        paths = [folder/f"{k}.{tag}" for k in self.keys]
        self.phase(lambda: None)
        self.phase(lambda: publish(folder/f"{self.key}.{tag}", payload))
        self.until(lambda: all(p.is_file() for p in paths))
        self.phase(lambda: require(all(read(p)[0] == payload for p in paths), "Cross-arm proof mismatch"))

    def start(self):
        self.begin_wait()
        mine = secrets.token_hex(32)
        self.phase(lambda: publish(self.mine, dict(launch=self.launch, host=socket.gethostname(),
                   pid=os.getpid(), arm=self.arm, rank=self.rank, nonce=mine)), heartbeat=False)
        self.until(lambda: all(p.is_file() for p in self.paths))
        self.starting = False

        def roster():
            hosts = {a: set() for a in ARMS}
            live_rows = []
            for path in self.paths:
                live, _ = read(path)
                a, r, _ = path.name.split(".")
                require((live["arm"], live["rank"], live["launch"]) == (a, int(r), self.launch),
                        "Cross-arm launch mismatch")
                pin(live["nonce"])
                if path == self.mine:
                    require(live["nonce"] == mine, "Replayed local lease")
                hosts[a].add(live["host"])
                live_rows.append(live)
            require(all(len(s) == 1 for s in hosts.values()) and not hosts[ARMS[0]] & hosts[ARMS[1]],
                    "Expected two separate eight-rank nodes")
            return fingerprint(live_rows)

        identity = self.phase(roster)
        challenge = secrets.token_hex(32)
        self.phase(lambda: publish(self.root/(self.key+".challenge"), dict(roster=identity, nonce=challenge)))
        paths = [self.root/(k+".challenge") for k in self.keys]
        self.until(lambda: all(p.is_file() for p in paths))

        def match():
            challenges = [read(p)[0] for p in paths]
            require(all(x["roster"] == identity for x in challenges)
                    and len({pin(x["nonce"]) for x in challenges}) == 16
                    and challenges[self.keys.index(self.key)]["nonce"] == challenge, "Stale challenge")
            return fingerprint(challenges)

        self.session = self.phase(match)
        self.mutual(self.root, "joined", self.session)
        self.limit = None

    def finish(self, reconcile):
        self.begin_wait()
        self.mutual(self.root, "live.done", self.session)
        if self.rank == 0:
            def verify():
                result = reconcile()
                require(result == EXPECTED, "Order summary drift")
                publish(self.root/self.arm/"order_verified.json",
                        dict(launch=self.launch, session=self.session, per_arm=16000, sha256=result))
        else:
            verify = lambda: None
        self.phase(verify)
        files = [self.root/arm/"order_verified.json" for arm in ARMS]
        self.until(lambda: all(p.is_file() for p in files))
        expected = dict(launch=self.launch, session=self.session, per_arm=16000, sha256=EXPECTED)
        self.phase(lambda: require(all(read(p)[0] == expected for p in files), "Final order mismatch"))
        self.mutual(self.root, "success", fingerprint(expected))
        self.phase(self.guard)


def expected_visits(rows, rank):
    """Second construction: global seeded permutation, then deal every eighth index."""
    import random
    for epoch in range(2):
        permutation = list(range(len(rows)))
        random.Random(20261211+epoch).shuffle(permutation)
        for offset in range(rank, len(rows), 8):
            yield epoch, rows[permutation[offset]]["id"]


def verify_visit(epoch, row, expected, plan, pcm, arm):
    require((epoch, row["id"]) == expected, "Visit order drift")
    quota = 18 if arm == "fixed18" else 0
    require(plan["pcm_sha256"] == pcm and type(plan["fixed"]) is int and plan["fixed"] == quota
            and all(t["retain"] == (0 if t["final"] else quota) for t in plan["turns"]),
            "Visit PCM or fixed quota drift")
    return dict(pcm_sha256=pcm, fixed=quota)


def reconcile_order(root, rows, plans, order, lr, steps=500):
    require(steps in (64, 128, 250, 500), "Unexpected prefix")
    hashes = []
    for arm in ARMS:
        digest = hashlib.sha256()
        for rank in range(8):
            with (root/arm/f"rank_{rank}.jsonl").open(encoding="utf-8") as ledger:
                expected = islice(expected_visits(rows, rank), steps*4)
                for j, ((epoch, uid), entry) in enumerate(zip(expected, map(json.loads, ledger), strict=True)):
                    step = j//4+1
                    rate = lr(step, 500)
                    require((entry["step"], entry["microbatch"], entry["epoch"], entry["id"]) ==
                            (step, j+1, epoch, uid), "Visit order drift")
                    require(entry["pcm_sha256"] == plans[uid]["pcm_sha256"] and type(entry["fixed"]) is int
                            and entry["fixed"] == (18 if arm == "fixed18" else 0), "PCM/quota mismatch")
                    if j % 4 == 3:
                        require(entry["learning_rate"] == rate and entry["no_frozen_grad_or_update"] is True,
                                "Update ledger drift")
                    digest.update(json.dumps([rank, j, epoch, uid, rate, entry["pcm_sha256"]]).encode())
        hashes.append(digest.hexdigest())
    require(hashes[0] == hashes[1] and (steps != 500 or hashes[0] == EXPECTED), "Preflight order mismatch")
    return hashes[0]

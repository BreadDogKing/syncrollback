"""Cross-arm liveness for the existing in-process gates, plus final visit reconciliation."""
from __future__ import annotations

import hashlib
from itertools import islice
import json
import os
import socket
import time

import torch

from stage01.paired_safety import ARMS, publish, read, require

WAIT_SECONDS = 7200
STALE_SECONDS = 600
POLL_SECONDS = 15


class Residency:
    """One lease per live rank. No background thread can keep a hung training loop alive."""
    def __init__(self, gate, store, device):
        self.root, self.arm, self.rank = gate.root, gate.arm, gate.rank
        self.launch = gate.launch
        self.store, self.device = store, device
        self.key = f"{self.arm}.{self.rank}"
        self.paths = [self.root/f"{a}.{r}.live" for a in ARMS for r in range(8)]
        self.mine = self.root/(self.key+".live")
        self.last = {}
        self.last_tick = None
        self.limit = None

    def start(self):
        publish(self.mine, dict(launch=self.launch, host=socket.gethostname(), pid=os.getpid(),
                                arm=self.arm, rank=self.rank))
        self.begin_wait()
        self.until(lambda: all(p.is_file() for p in self.paths))
        hosts = {a: set() for a in ARMS}
        for path in self.paths:
            live, _ = read(path)
            a, r, _ = path.name.split(".")
            require((live["arm"], live["rank"], live["launch"]) == (a, int(r), self.launch),
                    "Cross-arm launch mismatch")
            hosts[a].add(live["host"])
        require(all(len(s) == 1 for s in hosts.values()) and not hosts[ARMS[0]] & hosts[ARMS[1]],
                "Expected two separate eight-rank nodes")
        self.limit = None

    def check(self, force=False):
        now = time.monotonic()
        require(self.limit is None or now < self.limit, "Paired wall-clock limit")
        require(not (self.root/"ABORT").exists(), "Paired abort")
        if not force and self.last_tick is not None and now-self.last_tick < POLL_SECONDS:
            return
        os.utime(self.mine, None)
        self.last_tick = now
        for path in self.paths:
            if not path.is_file():
                require(self.limit is not None and path not in self.last, "Lost rank")
                continue
            stamp = path.stat().st_mtime_ns
            old, since = self.last.get(path, (None, now))
            if stamp != old:
                self.last[path] = (stamp, now)
            elif now-since >= STALE_SECONDS:
                require((self.root/(path.name+".done")).exists(), "Stale rank")

    def begin_wait(self):
        self.limit = time.monotonic()+WAIT_SECONDS

    def until(self, ready):
        # All eight ranks enter exactly one synchronized loop per condition.
        import torch.distributed as dist
        while True:
            self.check(force=True)
            self.store.set("safety/"+self.key, str(time.monotonic_ns()))
            flag = torch.tensor([int(ready())], dtype=torch.int32, device=self.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if flag.item():
                self.check()
                return
            time.sleep(POLL_SECONDS)

    def finish(self):
        self.begin_wait()
        publish(self.root/(self.mine.name+".done"), dict(launch=self.launch))
        self.until(lambda: all((self.root/(p.name+".done")).is_file() for p in self.paths))


def reconcile_order(root, rows, plans, order, lr):
    """Compare actual rank ledgers to both independent schedule generation and the preflight pin."""
    expected = "49b952e860f9cb17dc84f2add3fc7028627e9c48a347a61d973dd2a0716b7e23"
    for arm in ARMS:
        digest = hashlib.sha256()
        for rank in range(8):
            with (root/arm/f"rank_{rank}.jsonl").open(encoding="utf-8") as ledger:
                for j, ((epoch, row), entry) in enumerate(zip(islice(order(rows, rank), 2000),
                                                               map(json.loads, ledger), strict=True)):
                    step = j//4+1
                    rate = lr(step, 500)
                    require((entry["step"], entry["microbatch"], entry["epoch"], entry["id"]) ==
                            (step, j+1, epoch, row["id"]), "Visit order drift")
                    if j % 4 == 3:
                        require(entry["learning_rate"] == rate and entry["no_frozen_grad_or_update"] is True,
                                "Update ledger drift")
                    digest.update(json.dumps([rank, j, epoch, entry["id"], rate,
                                              plans[row["id"]]["pcm_sha256"]]).encode())
        require(digest.hexdigest() == expected, "Preflight order mismatch")
    return expected

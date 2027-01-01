"""External single-device R18 evaluation of a paused pair. Never writes a PASS."""
from __future__ import annotations

import argparse
from pathlib import Path

from stage01.paired_common import ARMS, read, require
from stage01.paired_safety import MILESTONES, PairedGate, snapshot
from stage01.safety_baseline import evaluate


def arrivals(root, launch, step):
    require(step in MILESTONES and not (root/"ABORT").exists(), "Not a live safety point")
    gate = PairedGate(root, launch, ARMS[0], root/ARMS[0], 0)
    for previous in MILESTONES[:MILESTONES.index(step)]:
        gate.previous = gate.verify(previous)
        gate.index += 1
    folder = root/f"gate_{step}"
    require(not (folder/"decision.json").exists(), "Decision already published")
    pins = gate._arrivals(step, folder)
    for arm in ARMS:
        ready, _ = read(folder/f"{arm}.ready", pins[arm])
        require(ready["checkpoint"] == snapshot(root, arm, step), "Checkpoint changed")
    return gate, pins


def run(args):
    root, step = args.root, args.step
    gate, pins = arrivals(root, args.launch_sha, step)
    args.approval_sha = gate.approval
    folder = root/f"gate_{step}"
    arm = args.arm
    ready, _ = read(folder/f"{arm}.ready", pins[arm])
    evaluate(args, gate.cases, folder, arm, step, root/arm/f"step_{step}", ready["checkpoint"])
    require(arrivals(root, args.launch_sha, step)[1] == pins, "Arrivals changed during evaluation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "whisper", "qwen", "simulsense"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--step", type=int, choices=MILESTONES, required=True)
    parser.add_argument("--launch-sha", required=True)
    run(parser.parse_args())

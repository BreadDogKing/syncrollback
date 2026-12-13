import argparse
import json
import math
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path


FATAL = re.compile(r"Traceback|RuntimeError|FATAL|ChildFailedError|Segmentation fault")
TASK = re.compile(r"\s*\|\s*(Pending|Running|Completed|Failed|Terminated|Canceled|Aborted)\s*\|")
STEP = re.compile(r"PROBE_OPTIMIZER_STEP world=24 epoch=(\d+) step=(\d+) loss=(\S+) grad_norm=(\S+)")


def steady_start(logs: list[str], statuses: list[str]) -> dict | None:
    if len(logs) != 3 or len(statuses) != 3 or not all(
        status in {"Running", "Completed"} for status in statuses
    ):
        return None
    joined = "\n".join(logs)
    if FATAL.search(joined):
        return None
    features = re.findall(r"PROBE_FEATURES rank=(\d+) samples=(\d+)", joined)
    ranks = re.findall(r"PROBE_DDP rank=(\d+) world=24\b", joined)
    expected = set(range(24))
    if len(features) != 24 or {int(rank) for rank, _ in features} != expected:
        return None
    if sum(int(count) for _, count in features) != 4096:
        return None
    if len(ranks) != 24 or set(map(int, ranks)) != expected:
        return None
    steps = STEP.findall(logs[0])
    if len(steps) < 10:
        return None
    if [int(step) for _, step, _, _ in steps] != list(range(1, len(steps) + 1)):
        return None
    if not all(math.isfinite(float(loss)) and math.isfinite(float(grad)) and float(grad) > 0
               for _, _, loss, grad in steps):
        return None
    epoch, step, loss, grad = steps[-1]
    return {"ranks": 24, "rows": 4096, "epoch": int(epoch), "step": int(step),
            "first_loss": float(steps[0][2]), "latest_loss": float(loss), "grad_norm": float(grad)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("run", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    while True:
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            reply = subprocess.run(
                ["vc", "list", "--show-all", "--days", "7", "--job", args.job],
                capture_output=True, text=True, timeout=25, check=True,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            print(stamp, "SCHEDULER_QUERY_FAILED", str(exc), flush=True)
        else:
            statuses = [match for line in reply.stdout.splitlines() if line.startswith(args.job)
                        for match in TASK.findall(line)]
            paths = [args.run / f"node{node_rank}.log" for node_rank in range(3)]
            logs = [path.read_text(errors="replace") if path.is_file() else "" for path in paths]
            joined = "\n".join(logs)
            print(stamp, args.job, statuses, "features", joined.count("PROBE_FEATURES rank="),
                  "ranks", joined.count("PROBE_DDP rank="), "steps", len(STEP.findall(logs[0])),
                  "fatal", bool(FATAL.search(joined)), flush=True)
            result = steady_start(logs, statuses)
            if result is not None:
                result.update(job=args.job, verified_at=stamp, statuses=statuses)
                with args.result.open("x") as handle:
                    json.dump(result, handle, indent=2)
                    handle.write("\n")
                print("STEADY_START", result, flush=True)
                return
        time.sleep(max(1, args.interval))


if __name__ == "__main__":
    main()

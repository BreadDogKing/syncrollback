"""Generate an isolated, synthetic-only two-route drill. No production source path accepted."""
import argparse
from pathlib import Path
import math
import struct
import sys
import subprocess
import time
import signal
import os

from stage01.native_session import encode, seal, limit

LENGTHS = (65440, 193280, 66080, 90880, 99520, 83840, 107840, 103040, 191360, 126880, 80160,
           96000, 96320, 72000, 107840, 208640, 154400, 206240, 184960, 208640, 115360)


def fixtures():
    items = []
    for i, n in enumerate(LENGTHS, 1):
        block = b"".join(struct.pack("<h", int(3000*math.sin(2*math.pi*(200+10*i)*j/16000)))
                         for j in range(16000))
        context = (block*18)[:(n+64000)*2]
        items.append(dict(case=f"A{i:02}", last=(n-1)//15360, samples=n, audio=context[64000:64000+2*n],
                          context=context, window=[32000, n+32000], adjacent=[0, n+64000],
                          trigger="synthetic", cue="tone", target="合成测试音"))
    return items


def supervise(package, work, relay, declaration, logs):
    """Run outside any judging process. Never restart, clean, reissue or overwrite."""
    logs.mkdir(mode=0o700)
    with (logs/"session.log").open("xb") as out:
        child = subprocess.Popen([sys.executable, "-B", str(package/"native_session.py"),
                                  str(work), str(relay), str(declaration)], stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        def on_term(signum, frame):
            raise SystemExit(128+signum)
        previous = signal.signal(signal.SIGTERM, on_term)
        cause = "normal"
        try:
            seal(logs/"started.json", encode(dict(pid=child.pid, supervisor=os.getpid())))
            total = time.monotonic()+limit("NATIVE_TOTAL_SECONDS", 28800)
            phase = batch = None
            stage_end = batch_end = total
            with (logs/"health.jsonl").open("x", buffering=1) as log:
                while child.poll() is None:
                    now = time.monotonic()
                    ready = sorted((work/"inbox").glob("*/batch-*/READY"))
                    if ready:
                        current = ready[-1].parent
                        if current.parent != phase:
                            phase = current.parent
                            stage_end = now+limit("NATIVE_STAGE_SECONDS", 3600)
                        if current != batch:
                            batch = current
                            batch_end = now+limit("NATIVE_BATCH_SECONDS", 900)
                        if (current/"accepted").exists():
                            batch_end = total
                    if now >= min(stage_end, batch_end, total):
                        raise TimeoutError("Supervisor deadline")
                    log.write(encode(dict(at=time.time(), alive=True, pid=child.pid)).decode()+"\n")
                    try:
                        child.wait(timeout=min(2, min(total, stage_end, batch_end)-now))
                    except subprocess.TimeoutExpired:
                        continue
            if child.returncode:
                cause = "client_failure"
            return child.returncode
        except BaseException as exc:
            cause = type(exc).__name__
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)
            seal(logs/"exit.json", encode(dict(exit_code=child.returncode, at=time.time(), cause=cause)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    service = commands.add_parser("supervise")
    for name in ("package", "work", "relay", "declaration", "logs"):
        service.add_argument(name, type=Path)
    args = p.parse_args()
    sys.exit(supervise(args.package, args.work, args.relay, args.declaration, args.logs))

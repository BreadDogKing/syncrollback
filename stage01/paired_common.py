"""Small, model-independent I/O and process supervision helpers."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import signal
import time
from contextlib import contextmanager

ARMS = ("fixed0", "fixed18")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    values = dict(pairs)
    require(len(values) == len(pairs), "Duplicate key")
    return values


def pin(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Expected SHA-256")
    return value


_UNPINNED = object()


def read(path, expected=_UNPINNED):
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not _UNPINNED:
        require(actual == pin(expected), f"Digest mismatch: {path.name}")
    return json.loads(raw, object_pairs_hook=unique), actual


def publish(path, value):
    """Atomic no-clobber publication on one shared filesystem."""
    temp = path.with_name("." + path.name + "." + secrets.token_hex(16))
    with temp.open("x", encoding="utf-8") as out:
        try:
            json.dump(value, out, sort_keys=True, ensure_ascii=False, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
            os.link(temp, path)
        finally:
            temp.unlink()
    return sha256(path)


def abort(root, details):
    try:
        publish(root/"ABORT", dict(details, utc=time.time()))
    except FileExistsError:
        pass


@contextmanager
def supervised(root, key, report):
    def terminate(signum, frame):
        raise SystemExit(128+signum)
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    except BaseException as exc:
        details = dict(key=key, error=type(exc).__name__, exited=time.time(),
                       exit_code=getattr(exc, "code", 1))
        try:
            abort(root, details)
        finally:
            publish(root/(key+".exit"), dict(details, **report()))
        raise
    else:
        publish(root/(key+".exit"), dict(key=key, exited=time.time(), exit_code=0, **report()))
    finally:
        signal.signal(signal.SIGTERM, previous)


def wait_limits(config):
    values = (config["CATCHUP_SECONDS"], config["REVIEW_SECONDS"])
    require(all(type(v) is int and v > 0 for v in values), "Invalid approved wait budgets")
    return values

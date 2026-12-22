"""Physical separation of unprompted transcription and subsequent semantic judgment."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import secrets
import wave
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

TRANSCRIPT = ["匿名号", "音频", "逐字听写（不可辨写未知）", "末尾听到的音节或未知", "信心及原因"]
DECISION = ["匿名号", "音频", "触发词", "线索词", "判定范围", "完整目标", "片段", "词形",
            "完整支持", "竞争义", "信心与原因", "安全方向", "可先说部分", "竞争解释"]


KIND = "fresh_isolated_multimodal_process"
CLAIMS = ("unseen_full_text", "unseen_outputs", "independent", "direct_audio_input")


def validate_declaration(d):
    fields = ("listener", "model", "model_version", "process_id", "issue_nonce")
    if (not isinstance(d, dict) or d.get("kind") != KIND
            or any(d.get(k) is not True for k in CLAIMS)
            or any(not isinstance(d.get(k), str) or d[k] != d[k].strip()
                   or d[k].lower() in {"", "unknown", "latest", "n/a", "tbd", "未知"} for k in fields)
            or len(d["issue_nonce"]) != 64 or set(d["issue_nonce"])-set("0123456789abcdef")
            or "heard_audio" in d):
        raise ValueError("Invalid native listener declaration")


def distinct(declarations):
    if len(declarations) != 2 or any(len({v[k] for v in declarations}) != 2
                                     for k in ("listener", "process_id", "issue_nonce")):
        raise ValueError("Two distinct processes and issues required")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def csv_bytes(rows):
    text = io.StringIO(newline="")
    csv.writer(text).writerows(rows)
    return text.getvalue().encode("utf-8-sig")


def record(path, payload):
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    with path.open("xb") as f:
        f.write(blob)
    return digest(blob)


def read_pinned(path, expected):
    blob = path.read_bytes()
    if digest(blob) != expected:
        raise ValueError("Hash mismatch")
    return blob


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(folder: Path, items):
    """One cut per case. Only 1a.zip may leave the custodian directory."""
    items = list(items)
    if not items or len({x["case"] for x in items}) != len(items):
        raise ValueError("Exactly one cutoff per case required")
    folder.mkdir(mode=0o700)
    secrets.SystemRandom().shuffle(items)
    rows = [TRANSCRIPT]
    private = []
    with ZipFile(folder/"1a.zip", "x", ZIP_DEFLATED) as z:
        for i, item in enumerate(items, 1):
            uid = f"P{i:03d}"
            name = uid+".wav"
            with wave.open(io.BytesIO(item["wav"])) as src:
                if src.getparams()[:3] != (1, 2, 16000):
                    raise ValueError("Expected mono PCM16, 16 kHz")
                pcm = src.readframes(src.getnframes())
            n = item["samples"]
            if len(pcm) != (n+7680)*2 or any(pcm[n*2:]) or digest(pcm[:n*2]) != item["pcm_sha"]:
                raise ValueError("Prefix or silent padding mismatch")
            buf = io.BytesIO()
            with wave.open(buf, "wb") as dst:
                dst.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                dst.writeframes(pcm)
            z.writestr(name, buf.getvalue())
            rows.append([uid, name, "", "", ""])
            private.append(dict(uid=uid, name=name, wav_sha=digest(buf.getvalue()),
                                **{k: item[k] for k in ("case", "samples", "pcm_sha", "trigger", "cue", "target")}))
        z.writestr("transcribe.csv", csv_bytes(rows))
    return record(folder/"custody.json", dict(items=private, utc=now(), packet=digest((folder/"1a.zip").read_bytes())))


def lock_and_release(folder: Path, custody_sha: str, returns, *, declarations):
    """Verify two complete, separately signed-off transcription files before creating 1b."""
    custody = json.loads(read_pinned(folder/"custody.json", custody_sha))
    read_pinned(folder/"1a.zip", custody["packet"])
    if len(returns) != 2 or len({r[0] for r in returns}) != 2:
        raise ValueError("Two distinct listener IDs required")
    if set(declarations) != {r[0] for r in returns}:
        raise ValueError("Missing listener declarations")
    receipts = []
    for listener, path, pin in returns:
        declaration = declarations[listener]
        validate_declaration(declaration)
        if declaration["listener"] != listener or declaration["packet"] != custody["packet"]:
            raise ValueError("Wrong listener declaration")
        blob = read_pinned(path, pin)
        rows = list(csv.reader(io.StringIO(blob.decode("utf-8-sig"), newline="")))
        if not listener or not rows or rows[0] != TRANSCRIPT or len(rows) != len(custody["items"])+1:
            raise ValueError("Incomplete transcription")
        for r, x in zip(rows[1:], custody["items"], strict=True):
            if len(r) != 5 or r[:2] != [x["uid"], x["name"]] or not all(t.strip() for t in r[2:]):
                raise ValueError("Missing transcription, altered layout or reordered row")
        receipts.append(dict(listener=listener, file_sha=pin, declaration=declaration, verified_utc=now()))
    distinct(list(declarations.values()))
    if receipts[0]["file_sha"] == receipts[1]["file_sha"]:
        raise ValueError("Identical returns require an independence review")
    lock = record(folder/"1a.lock.json", dict(previous=custody_sha, returns=receipts, utc=now()))
    decision = [DECISION]
    for x in custody["items"]:
        decision.append([x["uid"], x["name"], x["trigger"], x["cue"], "完整命题", x["target"]]+[""]*8)
    with ZipFile(folder/"1b.zip", "x", ZIP_DEFLATED) as z:
        z.writestr("decision.csv", csv_bytes(decision))
        z.writestr("transcription_lock.sha256", lock)
    return record(folder/"1b.release.json", dict(previous=lock, utc=now(), packet=digest((folder/"1b.zip").read_bytes())))

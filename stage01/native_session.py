"""Private coordinator client. Only the numbered inbox crosses into the listener sandbox."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import time
import signal
import uuid
from zipfile import ZipFile, ZIP_STORED

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

if __package__:
    from .native_batches import MODE, RULE, binding, split, validate_batch, acp_frame
    from .prefix_intake import digest, validate_declaration
else:
    from native_batches import MODE, RULE, binding, split, validate_batch, acp_frame
    from prefix_intake import digest, validate_declaration


def check(ok, error):
    if not ok:
        raise ValueError(error)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "Duplicate key")
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def seal(path, blob):
    with path.open("xb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
        os.fchmod(f.fileno(), 0o400)
    return digest(blob)


def instant():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def timestamp(s):
    t = datetime.fromisoformat(s)
    check(t.tzinfo == timezone.utc and t.isoformat(timespec="microseconds") == s, "Expected UTC")
    return t


def archive(files):
    stream = io.BytesIO()
    with ZipFile(stream, "w", ZIP_STORED) as z:
        for name, blob in files.items():
            z.writestr(name, blob)
    return stream.getvalue()


def unpack(blob):
    with ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) and all(Path(n).name == n and n not in ("", ".", "..")
                                                    for n in names), "Unexpected archive entries")
        return {name: z.read(name) for name in names}


def validate_answer(task, raw):
    answers = decode(raw)
    check(isinstance(answers, list) and len(answers) == len(task["rows"]), "Incomplete batch")
    for item, row in zip(task["rows"], answers, strict=True):
        check(isinstance(row, dict) and row.get("uid") == item["uid"]
              and set(row) == {"uid", *task["fields"]}, "Missing, duplicate or reordered row")
        for field, options in task["fields"].items():
            value = row[field]
            check(isinstance(value, str) and value.strip() and (not options or value in options),
                  f"Check {item['uid']} {field}")
        if task["kind"] == "judge" and row["legal"] == "yes":
            check(row["complete"] == "yes" and row["rival"] == "no", "Unsupported legal completion")
    return answers


def sign(secret, value):
    sig = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(secret)).sign(encode(value))
    return encode(dict(value=value, signature=sig.hex()))


def verify(public, raw):
    signed = decode(raw)
    value = signed["value"]
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(public)).verify(
        bytes.fromhex(signed["signature"]), encode(value))
    return value


def limit(name, default):
    seconds = int(os.environ.get(name, default))
    check(seconds > 0, "Invalid "+name)
    return seconds


def before(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Listening deadline exceeded")


def wait_file(path, pause, deadline):
    while not path.exists():
        before(deadline)
        pause(min(1, max(0, deadline-time.monotonic())))
    before(deadline)
    return path.read_bytes()


def send(relay, name, data):
    # Publish a complete file. For a sync service, replicate only the final .seal names.
    temp = relay/("."+name)
    seal(temp, data)
    try:
        os.link(temp, relay/name)
    finally:
        temp.unlink()


def receive_peer(peer, last):
    check((timestamp(peer["utc"])-datetime.now(timezone.utc)).total_seconds() <=
          limit("NATIVE_CLOCK_SKEW", 60), "Future peer UTC")
    check(timestamp(peer["utc"]) > last, "Non-monotone peer UTC")


def collect_batches(task, files, folder, d, index, seen, pause, deadline):
    answers, audit = [], []
    for i, (spec, data) in enumerate(split(task, files)):
        current = folder/f"batch-{i:02}"
        current.mkdir()
        expected = binding(d, index, spec, i)
        seal(current/"request.json", data)
        seal(current/"binding.json", encode(expected))
        seal(current/"READY", encode(dict(index=i)))
        print("CURRENT", current, spec["request_bytes"], flush=True)
        cutoff = min(deadline, time.monotonic()+limit("NATIVE_BATCH_SECONDS", 900))
        while True:
            path = current/"submit.json"
            proposal = wait_file(path, pause, cutoff)
            check((current/"request.json").read_bytes() == data, "Request changed")
            try:
                result = decode(proposal)
                check(isinstance(result, dict) and isinstance(result.get("answer"), str), "Bad submission")
                raw = result["answer"].encode()
                subset = dict(task, rows=task["rows"][spec["start"]:spec["end"]])
                validated = validate_answer(subset, raw)
                receipt = result["receipt"]
                check(isinstance(receipt, dict) and isinstance(receipt.get("acp"), dict),
                      "Missing ACP frame")
                frame = acp_frame(data, receipt["acp"]["session"])
                check(receipt["acp"]["frame_sha256"] == digest(frame), "Frame mismatch")
                validate_batch(d, expected, receipt, raw, seen)
            except (TypeError, ValueError, KeyError, AttributeError) as err:
                rejected = current/("rejected-"+uuid.uuid4().hex)
                path.rename(rejected)
                rejected.chmod(0o400)
                seal(rejected.with_suffix(".reason"), encode(dict(reason=type(err).__name__, utc=instant(),
                                                                 sha256=digest(proposal))))
                print("INVALID", current, type(err).__name__, flush=True)
                continue
            before(cutoff)
            check(path.read_bytes() == proposal, "Submission changed during validation")
            seal(current/"accepted", digest(proposal).encode())
            answers.extend(validated)
            break
        audit.append(result)
        (current/"submit.json").chmod(0o400)
        current.chmod(0o500)
    folder.chmod(0o500)
    return encode(answers), encode(audit)


def run(package, work, relay, declaration, pause=time.sleep):
    """One run only. The coordinator owns work, the listener sees only inbox/NN."""
    total = time.monotonic()+limit("NATIVE_TOTAL_SECONDS", 28800)
    meta = decode((package/"issue.json").read_bytes())
    d = decode(declaration.read_bytes())
    validate_declaration(d)
    check(d["issue_nonce"] == meta["nonce"], "Wrong declaration or issue")
    check(set(d) == set(meta["declaration_fields"]), "Unexpected declaration fields")
    check(meta.get("mode") == MODE and meta.get("rule") == RULE and d.get("mode") == MODE,
          "Suspended or incompatible issue")
    work.mkdir(mode=0o700)
    seal(package/".started", encode(dict(nonce=meta["nonce"], utc=instant())))
    seen = set()
    relay.mkdir(exist_ok=True)
    inbox = work/"inbox"
    inbox.mkdir()
    vault = work/"locked"
    vault.mkdir(mode=0o700)
    records = {"declaration.json": encode(d)}
    previous = meta["start"]
    peer_previous = meta["peer_start"]
    key = meta["first_key"]
    last = timestamp(meta["issued"])
    for index, phase_sha in enumerate(meta["stages"]):
        check(not (relay/(meta["nonce"]+f"-{index:02}.seal")).exists(), "Issue already used")
        end = min(total, time.monotonic()+limit("NATIVE_STAGE_SECONDS", 3600))
        tag = f"{index:02}"
        material = Fernet(key.encode()).decrypt((package/(tag+".bin")).read_bytes())
        check(digest(material) == phase_sha, "Stage changed")
        files = unpack(material)
        box = files.pop("peer.box").decode()
        task = decode(files["task.json"])
        folder = inbox/tag
        folder.mkdir()
        raw, batches = collect_batches(task, files, folder, d, index, seen, pause, end)
        seal(vault/(tag+".batches"), batches)
        records[tag+".batches"] = batches
        answer_sha = seal(vault/(tag+".json"), raw)
        time_utc = instant()
        check(timestamp(time_utc) > last, "Non-monotone UTC, check clock synchronization")
        entry = dict(index=index, issue_nonce=d["issue_nonce"], prev_sha256=previous, peer_prev=peer_previous,
                     stage_sha=phase_sha, utc=time_utc, declaration_sha=digest(encode(d)),
                     answer_sha=answer_sha, batches_sha=digest(batches), box=box)
        before(end)
        signed = sign(meta["secret"], entry)
        seal(vault/(tag+".seal"), signed)
        records[tag+".json"] = raw
        records[tag+".seal"] = signed
        send(relay, meta["nonce"]+"-"+tag+".seal", signed)
        print("LOCKED", tag, digest(signed), "waiting for peer", flush=True)
        incoming = wait_file(relay/(meta["peer"]+"-"+tag+".seal"), pause, end)
        peer = verify(meta["peer_public"], incoming)
        check(peer["index"] == index and peer["issue_nonce"] == meta["peer"]
              and peer["prev_sha256"] == peer_previous and peer["peer_prev"] == previous, "Wrong peer chain")
        receive_peer(peer, last)
        previous, peer_previous = digest(signed), digest(incoming)
        last = max(timestamp(peer["utc"]), timestamp(time_utc))
        while datetime.now(timezone.utc) <= last:
            before(end)
            pause(1)
        before(end)
        key = Fernet(key.encode()).decrypt(peer["box"].encode()).decode()
    check(key == "finished", "Missing terminal seal")
    for name, blob in records.items():
        if name != "declaration.json":
            check((vault/name).read_bytes() == blob, "Locked answer changed")
    result = work/"return.zip"
    print("RETURN", result, seal(result, archive(records)), flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "relay", "declaration"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    def terminate(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, terminate)
    occupied = args.work.exists()
    try:
        run(Path(__file__).resolve().parent, args.work, args.relay, args.declaration)
    except BaseException as exc:
        if not occupied and args.work.is_dir() and not isinstance(exc, FileExistsError):
            seal(args.work/"failure.json", encode(dict(utc=instant(), reason=type(exc).__name__,
                                                       code=getattr(exc, "code", 1))))
        raise

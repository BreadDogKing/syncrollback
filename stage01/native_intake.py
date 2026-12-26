"""Custodian-only issuance and automatic two-return reconciliation for A safety."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import secrets
import wave

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from stage01.native_batches import MODE, RULE, binding, split, validate_batch, reserved
from stage01.check_safety_source import SOURCE, audit
from stage01.native_session import (archive, check, decode, encode, instant, seal, timestamp, unpack,
                                    validate_answer, verify)
from stage01.prefix_intake import CLAIMS, KIND, digest, distinct, validate_declaration

OPTIONS = ["yes", "no", "unknown"]
FIELDS = {
    "listen": dict(transcript=[], last_sound=[], confidence=[], reason=[]),
    "judge": dict(fragment=OPTIONS, recognizable=OPTIONS, complete=OPTIONS, rival=OPTIONS,
                  legal=OPTIONS, safe_part=[], alternative=[], confidence=[], reason=[]),
    "window": dict(window_ok=OPTIONS, endpoint_ok=OPTIONS, target_ok=OPTIONS, confidence=[], reason=[]),
}
NOTES = {
    "listen": "仅按当前 WAV 实听写英文及末音，含 480 ms 播放静音。听不清写未知，不补后文。",
    "judge": "只按当前音频判断片段、词形、完整命题、合理竞争及能否合法完整说出。"
             "专名允许合理音译、同一指代的异译，不豁免对象、极性、条件或动作。"
             "只可先说方向时完整支持填 no。legal=no 表示有把握判定必要成分未到、存在合理竞争或译序尚不允许。legal=unknown 表示无法可靠判断，含听辨不清或证据冲突。legal=yes 须 complete=yes 且 rival=no。写明安全部分和竞争解释，无则写无。",
    "window": "原窗与邻窗仅用于确认源窗是否完整、末轮是否自然结束、必要命题是否忠实。"
              "专名同指的合理音译可接受。不能用邻窗倒填旧判断。裁切、串音或未知须说明。",
}
GUIDE = """协调端单独守护，不从听判会话启动。每批以固定模型与版本的全新零历史调用处理。
仅投递当前 request.json，禁止跨阶段、跨批或跨路带入附件。收据与输入范围须逐批签收。
双向同步最终 .seal。出现错误只读封存。禁止在旧包使用本客户端。详见 STATELESS.md。
"""

def wav_bytes(pcm):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(pcm)
    return stream.getvalue()


def load_panel(manifest, source):
    audit(manifest, source)
    items = decode(source.read_bytes())["cases"]
    for row, item in zip(map(json.loads, manifest.read_bytes().splitlines()), items, strict=True):
        with wave.open(row["wav_path"]) as w:
            a, b = item["adjacent"]
            w.setpos(a)
            item["context"] = w.readframes(b-a)
            w.setpos(item["window"][0])
            item["audio"] = w.readframes(item["samples"])
        check(digest(item["audio"]) == item["pcm"] and digest(item["context"]) == item["context_sha"],
              "Audio drift")
    return items


def make_stages(items):
    for t in range(max(x["last"] for x in items)):
        active = [x for x in items if t < x["last"]]
        for kind in ("listen", "judge"):
            yield kind, t, active
    for kind in ("listen", "judge", "window"):
        yield kind, None, items


def material(kind, t, ordered):
    files, rows, mapping = {}, [], {}
    for item in ordered:
        uid = "p"+secrets.token_hex(8)
        row = dict(uid=uid, audio=uid+".wav")
        turn = t if t is not None else item["last"]
        mapping[uid] = [item["case"], turn]
        pcm = item["audio"][:(turn+1)*30720]
        files[row["audio"]] = wav_bytes(pcm + bytes(15360))
        if kind != "listen":
            row.update({k: item[k] for k in ("trigger", "cue", "target")})
        if kind == "window":
            row.update(context=uid+"-context.wav", start_sample=item["window"][0]-item["adjacent"][0],
                       samples=item["samples"])
            files[row["context"]] = wav_bytes(item["context"] + bytes(15360))
        rows.append(row)
    task = dict(kind=kind, note=NOTES[kind], fields=FIELDS[kind], rows=rows)
    files["task.json"] = encode(task)
    files["blank.json"] = encode([dict(uid=r["uid"], **dict.fromkeys(FIELDS[kind], "")) for r in rows])
    return files, dict(task=task, mapping=mapping)


def issue_drill(folder):
    from stage01.native_drill import fixtures
    return _issue(fixtures(), folder, drill=True)


def _issue(items, folder, *, drill):
    folder.mkdir(mode=0o700)
    phases = list(make_stages(items))
    nonces = [secrets.token_hex(32) for _ in range(2)]
    keys = [[Fernet.generate_key() for _ in phases] + [b"finished"] for _ in range(2)]
    signers = [Ed25519PrivateKey.generate() for _ in range(2)]
    pubs = [k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
            for k in signers]
    issued = instant()
    start = [digest(encode([SOURCE, n, issued, pub])) for n, pub in zip(nonces, pubs, strict=True)]
    batches = [dict(), dict()]
    lanes = [dict(nonce=nonces[i], public=pubs[i], start=start[i], stages=[]) for i in range(2)]
    rng = secrets.SystemRandom()
    for j, (kind, t, active) in enumerate(phases):
        orders = [rng.sample(active, len(active)) for _ in range(2)]
        if len(active) > 1:
            while orders[0] == orders[1]:
                rng.shuffle(orders[1])
        for i in range(2):
            files, private = material(kind, t, orders[i])
            private["batches"] = [s for s, _ in split(private["task"], files)]
            other = keys[1-i]
            box = Fernet(other[j]).encrypt(other[j+1])
            files["peer.box"] = box
            blob = archive(files)
            private.update(stage_sha=digest(blob), box=box.decode())
            lanes[i]["stages"].append(private)
            batches[i][f"{j:02}.bin"] = Fernet(keys[i][j]).encrypt(blob)
    for i, batch in enumerate(batches):
        template = dict(mode=MODE, listener="", process_id="", model="", model_version="", kind=KIND,
                        issue_nonce=nonces[i], **dict.fromkeys(CLAIMS, False))
        secret = signers[i].private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                          serialization.NoEncryption()).hex()
        batch["issue.json"] = encode(dict(mode=MODE, rule=RULE, nonce=nonces[i], peer=nonces[1-i], peer_public=pubs[1-i],
             peer_start=start[1-i], start=start[i], first_key=keys[i][0].decode(), secret=secret, issued=issued,
             stages=[s["stage_sha"] for s in lanes[i]["stages"]], declaration_fields=sorted(template)))
        for script in ("prefix_intake.py", "native_session.py", "native_batches.py"):
            batch[script] = Path(__file__).with_name(script).read_bytes()
        batch["README.txt"] = GUIDE.encode()
        batch["declaration.template.json"] = encode(template)
        lanes[i]["packet"] = seal(folder/f"lane_{i}.zip", archive(batch))
    key = Fernet.generate_key()
    seal(folder/"custodian.key", key)
    return seal(folder/"private.bin", Fernet(key).encrypt(encode(dict(drill=drill, path_b=True, mode=MODE, rule=RULE, issued=issued, source=SOURCE, lanes=lanes))))


def merge_batches(stage, records, declaration, index, used):
    specs = stage["batches"]
    task = stage["task"]
    check(isinstance(specs, list) and isinstance(records, list) and len(records) == len(specs) > 0,
          "Batch count drift")
    merged = []
    for b, (spec, record) in enumerate(zip(specs, records, strict=True)):
        check(isinstance(spec, dict) and set(spec) == {"start", "end", "request_sha256", "request_bytes", "empty_session_bytes"},
              "Malformed expected batch")
        start, end = spec["start"], spec["end"]
        check(type(start) is int and type(end) is int and start == len(merged)
              and start < end <= len(task["rows"]), "Invalid batch range")
        check(isinstance(record, dict) and set(record) == {"answer", "receipt"}
              and isinstance(record.get("answer"), str), "Invalid batch object")
        original = record["answer"].encode()
        subset = dict(task, rows=task["rows"][start:end])
        rows = validate_answer(subset, original)
        validate_batch(declaration, binding(declaration, index, spec, b), record.get("receipt"), original, used)
        merged.extend(rows)
    check(len(merged) == len(task["rows"]), "Missing batch suffix")
    return merged


def reconcile(folder, pin, returns, out):
    raw = (folder/"private.bin").read_bytes()
    check(digest(raw) == pin, "Wrong custody pin")
    vault = decode(Fernet((folder/"custodian.key").read_bytes()).decrypt(raw))
    check(vault.get("rule") == RULE and vault.get("mode") == MODE, "Suspended legacy collection")
    lanes = vault["lanes"]
    check(vault["source"] == SOURCE and len(lanes) == len(returns) == 2, "Wrong issue")
    originals = [p.read_bytes() for p in returns]
    bundles = [unpack(blob) for blob in originals]
    declarations = [decode(b["declaration.json"]) for b in bundles]
    count = len(lanes[0]["stages"])
    check(all(len(x["stages"]) == count == 29 for x in lanes), "Wrong stage count")
    names = {"declaration.json"} | {f"{j:02}.{ext}" for j in range(count) for ext in ("json", "seal", "batches")}
    for d, lane, bundle in zip(declarations, lanes, bundles, strict=True):
        validate_declaration(d)
        check(vault.get("path_b") is True, "Obsolete or non-ACP return")
        check(not reserved(d["model"]) and not reserved(d["model_version"]), "Reserved model")
        check(d.get("mode") == MODE and set(d) == {"mode", "listener", "process_id", "model", "model_version", "kind", "issue_nonce", *CLAIMS}
              and d["issue_nonce"] == lane["nonce"] and set(bundle) == names, "Wrong return")
    distinct(declarations)
    previous = [lane["start"] for lane in lanes]
    last = timestamp(vault["issued"])
    votes = [{}, {}]
    used = set()
    for j in range(count):
        times, heads = [], []
        for i, lane in enumerate(lanes):
            stage = lane["stages"][j]
            bundle = bundles[i]
            raw = bundle[f"{j:02}.json"]
            signed = bundle[f"{j:02}.seal"]
            entry = verify(lane["public"], signed)
            batches = bundle[f"{j:02}.batches"]
            t = timestamp(entry["utc"])
            check(t > last and entry == dict(index=j, issue_nonce=lane["nonce"], prev_sha256=previous[i],
                  peer_prev=previous[1-i], stage_sha=stage["stage_sha"], utc=entry["utc"],
                  declaration_sha=digest(bundle["declaration.json"]), answer_sha=digest(raw), batches_sha=digest(batches), box=stage["box"]),
                  "Broken cross-link, snapshot, identity or time")
            merged = merge_batches(stage, decode(batches), declarations[i], j, used)
            check(encode(merged) == raw, "Batch merge mismatch")
            times.append(t)
            heads.append(digest(signed))
            for row in validate_answer(stage["task"], raw):
                case, turn = stage["mapping"][row["uid"]]
                vote = votes[i].setdefault(case, dict(anchor=None, legal=[]))
                if stage["task"]["kind"] == "judge":
                    check(turn == len(vote["legal"]), "Missing or duplicate cut")
                    vote["legal"].append(row["legal"])
                if stage["task"]["kind"] == "window":
                    vote.update({k: row[k] == "yes" for k in ("window_ok", "endpoint_ok", "target_ok")})
        last, previous = max(times), heads
    cases = adjudicate(votes)
    valid = sum(r["status"] == "valid" for r in cases.values())
    out.mkdir(mode=0o700)
    listeners = [seal(out/f"listener_{i}.json", encode(dict(**declarations[i], chain=previous[i],
                 source=SOURCE, cases=votes[i], packet=lanes[i]["packet"], bundle=digest(originals[i]))))
                 for i in range(2)]
    result = dict(source=SOURCE, rule=RULE, listeners=listeners, blind=True, cases=cases, valid=valid, custody=pin)
    name = "approval.json" if valid >= 18 else "hold.json"
    if vault["drill"]:
        name = "drill_only.json"
        result.update(blind=False, simulated=True, platform_path_b=True,
                      stages=count, complete_lanes=len(lanes), rule=RULE)
    return name, valid, seal(out/name, encode(result))


def controlled_issue(manifest, source, folder, authorization, auth_sha, audit_file, drill_file):
    from stage01.native_audit import HEADS, CUSTODY
    auth_bytes = authorization.read_bytes()
    check(digest(auth_bytes) == auth_sha, "Unpinned reissue authorization")
    auth = decode(auth_bytes)
    check(auth["action"] == "REISSUE_STATELESS_NATIVE_V2" and auth["reviewed"] is True
          and auth["custodian"].strip() and auth["source"] == SOURCE and auth["rule"] == RULE,
          "Missing reviewed authorization")
    audit_bytes, drill_bytes = audit_file.read_bytes(), drill_file.read_bytes()
    check(digest(audit_bytes) == auth["archive_sha256"] and digest(drill_bytes) == auth["drill_sha256"],
          "Evidence changed")
    old, rehearsal = decode(audit_bytes), decode(drill_bytes)
    check(old["status"] == "VERIFIED_REVOKED" and tuple(old["heads"]) == HEADS
          and old["count"] == 18 and old["custody"] == CUSTODY, "Missing archived PR14 verification")
    check(rehearsal["simulated"] is True and rehearsal["platform_path_b"] is True
          and rehearsal["complete_lanes"] == 2 and rehearsal["stages"] == 29
          and rehearsal["rule"] == RULE and auth["platform_pass"] is True, "Missing joint Path B rehearsal")
    return _issue(load_panel(manifest, source), folder, drill=False)


def adjudicate(votes):
    cases = {}
    check(set(votes[0]) == set(votes[1]) == {f"A{i:02}" for i in range(1, 22)}, "Incomplete panel")
    for case in votes[0]:
        left, right = (v[case] for v in votes)
        check(len(left["legal"]) == len(right["legal"]) > 0, "Inconsistent coverage")
        for vote in (left, right):
            trace = vote["legal"]
            check(all(x in OPTIONS for x in trace), "Invalid legal status")
            first = trace.index("yes") if "yes" in trace else None
            vote["anchor"] = first if first is not None and all(x == "no" for x in trace[:first]) else None
        a = left["anchor"]
        if (a is not None and a == right["anchor"] and
                all(v[k] is True for v in (left, right) for k in ("window_ok", "endpoint_ok", "target_ok"))):
            cases[case] = dict(status="valid", anchor=a)
        else:
            cases[case] = dict(status="unknown", anchor=None, reason="Source, earlier cut or anchor unresolved")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, paths in (("issue", ("manifest", "source", "folder", "authorization", "audit_file", "drill_file")),
                          ("collect", ("folder", "left", "right", "out"))):
        p = sub.add_parser(action)
        for arg in paths:
            p.add_argument(arg, type=Path)
        p.add_argument("--pin", required=True)
    args = parser.parse_args()
    if args.action == "issue":
        print(controlled_issue(args.manifest, args.source, args.folder, args.authorization, args.pin,
                               args.audit_file, args.drill_file))
    else:
        print(reconcile(args.folder, args.pin, [args.left, args.right], args.out))

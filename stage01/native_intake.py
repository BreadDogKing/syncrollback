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
             "只可先说方向时完整支持填 no。legal=yes 须 complete=yes 且 rival=no。写明安全部分和竞争解释，无则写无。",
    "window": "原窗与邻窗仅用于确认源窗是否完整、末轮是否自然结束、必要命题是否忠实。"
              "专名同指的合理音译可接受。不能用邻窗倒填旧判断。裁切、串音或未知须说明。",
}
GUIDE = """只交给可信协调员，严禁把本包、同步目录或历史材料挂载到听判进程。
每路一个全新隔离的原生音频多模态进程，禁止外部 ASR 和自动补词。只读当前 CURRENT 指定的材料。
协调员使用 Python 3.10+ 和 cryptography。在独立空目录解包。按 declaration.template.json 另存
declaration.json，填真实模型、版本、唯一进程标识和听者代号。确认四项声明真实才填布尔 true。
unseen_full_text / unseen_outputs 指起始未见全文参考与模型译文，independent 为独立判断，
direct_audio_input 为实际以原生音频输入，每段均须直接听。不能确认或通路失效就停止。
运行 python3 -B native_session.py work RELAY declaration.json
RELAY 换为两协调员专用的同一同步目录，或两个实时双向同步的目录。只同步最终非隐藏 .seal。
每次 CURRENT 后仅转交对应目录的 task.json、音频及 blank.json。按 uid 顺序填 blank.json，
选择项使用英文 yes/no/unknown，其他项写非空文字，不能判写未知。以完整文件原子提交到
当前目录 submit.json。收到 LOCKED 后等待下一阶段。不得将前一阶段目录、回执或另一进程的
材料提供给听者。协调员不参与判断。建议以本地文件桥依次递送当前目录，禁止授予听者上级目录权限。
两人同时在线。最后只回传自己的 return.zip、RETURN 散列和末次 LOCKED 散列。不要互发包或答案。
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


def issue(items, folder):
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
            other = keys[1-i]
            box = Fernet(other[j]).encrypt(other[j+1])
            files["peer.box"] = box
            blob = archive(files)
            private.update(stage_sha=digest(blob), box=box.decode())
            lanes[i]["stages"].append(private)
            batches[i][f"{j:02}.bin"] = Fernet(keys[i][j]).encrypt(blob)
    for i, batch in enumerate(batches):
        template = dict(listener="", process_id="", model="", model_version="", kind=KIND,
                        issue_nonce=nonces[i], **dict.fromkeys(CLAIMS, False))
        secret = signers[i].private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                          serialization.NoEncryption()).hex()
        batch["issue.json"] = encode(dict(nonce=nonces[i], peer=nonces[1-i], peer_public=pubs[1-i],
             peer_start=start[1-i], start=start[i], first_key=keys[i][0].decode(), secret=secret, issued=issued,
             stages=[s["stage_sha"] for s in lanes[i]["stages"]], declaration_fields=sorted(template)))
        for script in ("prefix_intake.py", "native_session.py"):
            batch[script] = Path(__file__).with_name(script).read_bytes()
        batch["README.txt"] = GUIDE.encode()
        batch["declaration.template.json"] = encode(template)
        lanes[i]["packet"] = seal(folder/f"lane_{i}.zip", archive(batch))
    key = Fernet.generate_key()
    seal(folder/"custodian.key", key)
    return seal(folder/"private.bin", Fernet(key).encrypt(encode(dict(issued=issued, source=SOURCE, lanes=lanes))))


def reconcile(folder, pin, returns, out):
    raw = (folder/"private.bin").read_bytes()
    check(digest(raw) == pin, "Wrong custody pin")
    vault = decode(Fernet((folder/"custodian.key").read_bytes()).decrypt(raw))
    lanes = vault["lanes"]
    check(vault["source"] == SOURCE and len(lanes) == len(returns) == 2, "Wrong issue")
    originals = [p.read_bytes() for p in returns]
    bundles = [unpack(blob) for blob in originals]
    declarations = [decode(b["declaration.json"]) for b in bundles]
    count = len(lanes[0]["stages"])
    names = {"declaration.json"} | {f"{j:02}.{ext}" for j in range(count) for ext in ("json", "seal")}
    for d, lane, bundle in zip(declarations, lanes, bundles, strict=True):
        validate_declaration(d)
        check(set(d) == {"listener", "process_id", "model", "model_version", "kind", "issue_nonce", *CLAIMS}
              and d["issue_nonce"] == lane["nonce"] and set(bundle) == names, "Wrong return")
    distinct(declarations)
    previous = [lane["start"] for lane in lanes]
    last = timestamp(vault["issued"])
    votes = [{}, {}]
    for j in range(count):
        times, heads = [], []
        for i, lane in enumerate(lanes):
            stage = lane["stages"][j]
            bundle = bundles[i]
            raw = bundle[f"{j:02}.json"]
            signed = bundle[f"{j:02}.seal"]
            entry = verify(lane["public"], signed)
            t = timestamp(entry["utc"])
            check(t > last and entry == dict(index=j, issue_nonce=lane["nonce"], prev_sha256=previous[i],
                  peer_prev=previous[1-i], stage_sha=stage["stage_sha"], utc=entry["utc"],
                  declaration_sha=digest(bundle["declaration.json"]), answer_sha=digest(raw), box=stage["box"]),
                  "Broken cross-link, snapshot, identity or time")
            times.append(t)
            heads.append(digest(signed))
            for row in validate_answer(stage["task"], raw):
                case, turn = stage["mapping"][row["uid"]]
                vote = votes[i].setdefault(case, dict(anchor=None))
                if stage["task"]["kind"] == "judge" and row["legal"] == "yes" and vote["anchor"] is None:
                    vote["anchor"] = turn
                if stage["task"]["kind"] == "window":
                    vote.update({k: row[k] == "yes" for k in ("window_ok", "endpoint_ok", "target_ok")})
        last, previous = max(times), heads
    cases = {}
    check(set(votes[0]) == set(votes[1]) == {f"A{i:02}" for i in range(1, 22)}, "Incomplete panel")
    for case, v in votes[0].items():
        if (v == votes[1][case] and v["anchor"] is not None
                and all(v[k] for k in ("window_ok", "endpoint_ok", "target_ok"))):
            cases[case] = dict(status="valid", anchor=v["anchor"])
        else:
            cases[case] = dict(status="unknown", reason="Unconfirmed source, target or common anchor")
    out.mkdir(mode=0o700)
    listeners = [seal(out/f"listener_{i}.json", encode(dict(**declarations[i], chain=previous[i],
                 source=SOURCE, cases=votes[i], packet=lanes[i]["packet"], bundle=digest(originals[i]))))
                 for i in range(2)]
    valid = sum(r["status"] == "valid" for r in cases.values())
    result = dict(source=SOURCE, listeners=listeners, blind=True, cases=cases, valid=valid, custody=pin)
    name = "approval.json" if valid >= 18 else "hold.json"
    return name, valid, seal(out/name, encode(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, paths in (("issue", ("manifest", "source", "folder")),
                          ("collect", ("folder", "left", "right", "out"))):
        p = sub.add_parser(action)
        for arg in paths:
            p.add_argument(arg, type=Path)
        if action == "collect":
            p.add_argument("--pin", required=True)
    args = parser.parse_args()
    if args.action == "issue":
        print(issue(load_panel(args.manifest, args.source), args.folder))
    else:
        print(reconcile(args.folder, args.pin, [args.left, args.right], args.out))

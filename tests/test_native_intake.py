"""Simulated coordination in empty directories with synthetic PCM and no model calls."""
import time
import json
import base64
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from cryptography.fernet import Fernet, InvalidToken

from stage01 import native_intake as ni
from stage01 import native_session as ns
from stage01.prefix_intake import validate_declaration


LENGTHS = (65440, 193280, 66080, 90880, 99520, 83840, 107840, 103040, 191360, 126880, 80160,
           96000, 96320, 72000, 107840, 208640, 154400, 206240, 184960, 208640, 115360)


def synthetic():
    return [dict(case=f"A{i:02}", last=(n-1)//15360, samples=n,
                 audio=bytes([i, 0])*n, context=bytes([i, 0])*(n+64000),
                 window=[32000, n+32000], adjacent=[0, n+64000], trigger="hidden_trigger",
                 cue="hidden_cue", target="hidden_target") for i, n in enumerate(LENGTHS, 1)]


def unpack_lane(folder, lane):
    package = folder/f"p{lane}"
    package.mkdir()
    raw = (folder/f"lane_{lane}.zip").read_bytes()
    for name, blob in ns.unpack(raw).items():
        (package/name).write_bytes(blob)
        assert all(w not in blob for w in (b"hidden_trigger", b"hidden_target", b"hidden_cue"))
    meta = ns.decode((package/"issue.json").read_bytes())
    with pytest.raises(InvalidToken):
        Fernet(meta["first_key"].encode()).decrypt((package/"01.bin").read_bytes())
    d = ns.decode((package/"declaration.template.json").read_bytes())
    d.update(listener=f"route-{lane}", model="fixture-engine", model_version="v2", process_id=f"run-{lane}",
             unseen_full_text=True, unseen_outputs=True, independent=True, direct_audio_input=True)
    declaration = folder/f"test{lane}.json"
    declaration.write_bytes(ns.encode(d))
    occupied = folder/f"existing{lane}"
    occupied.mkdir()
    with pytest.raises(FileExistsError):
        ns.run(package, occupied, folder/"no-relay", declaration)
    assert not (package/".started").exists()
    return package, declaration, meta


def answer(folder, unknown, mapping):
    raw = (folder/"request.json").read_bytes()
    binding = ns.decode((folder/"binding.json").read_bytes())
    contents = ns.decode(raw)["contents"]
    assert len(contents) == 1 and len(raw) == binding["request_bytes"] <= 8*1024**2
    parts = contents[0]["parts"]
    task = ns.decode(parts[0]["text"])
    media = [base64.b64decode(x["inlineData"]["data"]) for x in parts if "inlineData" in x]
    assert len(media) == len(task["rows"])*(2 if task["kind"] == "window" else 1)
    rows = []
    for i, item in enumerate(task["rows"], binding["start"]):
        row = dict(uid=item["uid"])
        if task["kind"] == "listen":
            assert set(item) == {"uid", "audio"}
        for k, options in task["fields"].items():
            row[k] = "yes" if options else "simulated"
        if task["kind"] == "judge":
            row["rival"] = "no"
            case, turn = mapping[row["uid"]]
            if turn == 0:
                row["legal"] = "unknown" if unknown == 4 and case == "A18" else "no"
        if task["kind"] == "window" and int(mapping[row["uid"]][0][1:]) > 18:
            row["window_ok"] = "unknown"
        rows.append(row)
    result = ns.encode(rows)
    receipt = dict(call_id=uuid.uuid4().hex, mode=ns.MODE, fresh_process=True, direct_audio_input=True,
                   history_count=0, actual_model=binding["model"], actual_version=binding["model_version"],
                   answer_sha256=ns.digest(result), binding=binding, transport_bytes=len(raw))
    from stage01.native_batches import acp_frame, log_evidence
    frame = acp_frame(raw, "sid")
    log = "keyringAuth success\nstreamGenerateContent Trace: example-trace ResponseID: "+receipt["call_id"]
    receipt.update(transport_bytes=len(frame), acp=dict(transport="agy-acp-stdio-v1", runtime_model=binding["model"],
                   session="sid", tools=0, stopReason="end_turn", errors=[], scanned=True, ids=log_evidence(log),
                   log=log, log_sha256=ns.digest(log.encode()), raw_log_sha256=ns.digest(log.encode()),
                   frame_sha256=ns.digest(frame), usage=dict(inputTokens=1, outputTokens=1)))
    ns.send(folder, "submit.json", ns.encode(dict(answer=result.decode(), receipt=receipt)))
    return binding["end"], len(task["rows"]), len(raw), sum(map(len, media))


def exercise(root, unknown):
    folder = root/"custodian"
    pin = ni._issue(synthetic(), folder, drill=False)
    # Test harness only. Ground truth comes from a freshly generated synthetic panel.
    key = (folder/"custodian.key").read_bytes()
    oracle = ns.decode(Fernet(key).decrypt((folder/"private.bin").read_bytes()))["lanes"]
    lanes = [unpack_lane(folder, i) for i in range(2)]
    assert len(lanes[0][2]["stages"]) == 29
    relay = root/"relay"
    works = [root/f"work{i}" for i in range(2)]
    deadline = time.monotonic()+180
    stats = []

    def pause(_):
        if time.monotonic() > deadline:
            raise TimeoutError("Simulated peer timeout")
        time.sleep(.002)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(ns.run, p, w, relay, d, pause)
                   for (p, d, _), w in zip(lanes, works, strict=True)]
        for j in range(len(lanes[0][2]["stages"])):
            for i, w in enumerate(works):
                stage = w/"inbox"/f"{j:02}"
                batch = end = 0
                expected = sum((n-1)//15360 > j//2 for n in LENGTHS) if j < 26 else 21
                while end < expected:
                    current = stage/f"batch-{batch:02}"
                    while not (current/"READY").exists():
                        if futures[i].done():
                            futures[i].result()
                        pause(0)
                    if i == 1 and batch == 0:
                        while not (works[0]/"locked"/f"{j:02}.seal").exists():
                            pause(0)
                        assert not (works[0]/"inbox"/f"{j+1:02}").exists()
                    end, count, size, media = answer(current, unknown if i == 1 else 0, oracle[i]["stages"][j]["mapping"])
                    stats.append(dict(lane=i, phase=j, batch=batch, count=count, size=size, wav=media))
                    batch += 1
        (root/"stats.json").write_text(json.dumps(stats))
        returns = [f.result() for f in futures]
    p, d, _ = lanes[0]
    with pytest.raises(FileExistsError):
        ns.run(p, root/"new_work", relay, d, pause)
    assert all(f.stat().st_mode & 0o222 == 0 for w in works for f in (w/"locked").iterdir())
    return folder, pin, returns


@pytest.mark.parametrize("unknown", [3, 4])
def test_interlock_eligibility_and_no_replay(tmp_path, unknown):
    folder, pin, returns = exercise(tmp_path, unknown)
    out = tmp_path/"review"
    name, n, _ = ni.reconcile(folder, pin, returns, out)
    assert n == 21-unknown
    row = ns.decode((out/name).read_bytes())["cases"]["A18"]
    assert row["anchor"] == (None if unknown == 4 else 1)
    assert name == ("approval.json" if n >= 18 else "hold.json")
    assert (out/"approval.json").exists() is (n >= 18)
    with pytest.raises(FileExistsError):
        ni.reconcile(folder, pin, returns, out)
    with pytest.raises(ValueError):
        ni.reconcile(folder, pin, returns[::-1], tmp_path/"swapped")
    snap = ns.unpack(returns[0].read_bytes())
    snap["00.json"] += b" "
    bad = tmp_path/"bad.zip"
    bad.write_bytes(ns.archive(snap))
    with pytest.raises(ValueError, match="Broken"):
        ni.reconcile(folder, pin, [bad, returns[1]], tmp_path/"tamper")
    assert not (tmp_path/"tamper").exists()


@pytest.mark.parametrize("field,bad", [("model_version", ""), ("model", "unknown"), ("kind", "human"),
                                       ("direct_audio_input", 1), ("independent", False),
                                       ("unseen_full_text", "true"), ("unseen_outputs", None)])
def test_honest_declaration(field, bad):
    d = dict(listener="L", model="fixture-engine", model_version="v2", process_id="sim", issue_nonce="1"*64,
             kind=ni.KIND, unseen_full_text=True, unseen_outputs=True, independent=True, direct_audio_input=True)
    d[field] = bad
    with pytest.raises(ValueError):
        validate_declaration(d)


def test_prior_unknown_does_not_move_anchor():
    from copy import deepcopy
    panel = {f"A{i:02}": dict(legal=["no", "yes", "unknown"], window_ok=i <= 18,
                              target_ok=True, endpoint_ok=True) for i in range(1, 22)}
    votes = [deepcopy(panel), deepcopy(panel)]
    votes[0]["A18"]["legal"][0] = "unknown"
    result = ni.adjudicate(votes)
    assert sum(r["status"] == "valid" for r in result.values()) == 17
    assert result["A18"]["anchor"] is None
    votes[0]["A18"]["legal"][0] = "no"
    votes[1]["A18"]["legal"][2] = "no"
    votes[1]["A18"]["confidence"] = "other"
    result = ni.adjudicate(votes)
    assert sum(r["status"] == "valid" for r in result.values()) == 18
    assert result["A18"]["anchor"] == 1


def test_reject_stale_peer_before_unlock():
    stamp = ns.instant()
    with pytest.raises(ValueError, match="peer UTC"):
        ns.receive_peer(dict(utc=stamp), ns.timestamp(stamp))


def test_legacy_readonly_prefix(tmp_path):
    from stage01.native_audit import verify_prefix
    from cryptography.hazmat.primitives import serialization
    secrets = [ns.Ed25519PrivateKey.generate() for _ in range(2)]
    public = [k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
              for k in secrets]
    now = ns.instant()
    nonce = [str(i)*64 for i in range(2)]
    prev = [ns.digest(ns.encode([ni.SOURCE, nonce[i], now, public[i]])) for i in range(2)]
    roster = dict(issued=now, lanes=[dict(start=prev[i], nonce=nonce[i], public=public[i],
                  stages=[str(j)*64 for j in range(9)], boxes=[ns.digest(str(j).encode()) for j in range(9)])
                  for i in range(2)])
    for j in range(9):
        heads = []
        for i in range(2):
            time.sleep(.001)
            event = dict(utc=ns.instant(), issue_nonce=nonce[i], index=j, stage_sha=str(j)*64,
                         box=str(j), answer_sha="c"*64, declaration_sha="d"*64,
                         prev_sha256=prev[i], peer_prev=prev[1-i])
            signed = ns.encode(dict(value=event, signature=secrets[i].sign(ns.encode(event)).hex()))
            heads.append(ns.seal(tmp_path/f"{nonce[i]}-{j:02}.seal", signed))
        prev = heads
    assert verify_prefix(tmp_path, roster, heads)["heads"] == heads
    with pytest.raises(ValueError):
        verify_prefix(tmp_path, roster, heads[::-1])

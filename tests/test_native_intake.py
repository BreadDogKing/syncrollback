"""Simulated coordination in empty directories with synthetic PCM and no model calls."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from cryptography.fernet import Fernet, InvalidToken

from stage01 import native_intake as ni
from stage01 import native_session as ns
from stage01.prefix_intake import validate_declaration


def synthetic():
    return [dict(case=f"A{i:02}", last=n-1, samples=15360*n,
                 audio=bytes([i, 0])*15360*n, context=b"\x03\x00"*1600,
                 window=[100, 200], adjacent=[0, 300], trigger="hidden_trigger",
                 cue="hidden_cue", target="hidden_target") for i, n in enumerate((5, 13, 5, 6, 7, 6, 8, 7, 13, 9, 6, 7, 7, 5, 8, 14, 11, 14, 13, 14, 8), 1)]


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
    d.update(listener=f"route-{lane}", model="simulator", model_version="test1", process_id=f"run-{lane}",
             unseen_full_text=True, unseen_outputs=True, independent=True, direct_audio_input=True)
    declaration = folder/f"test{lane}.json"
    declaration.write_bytes(ns.encode(d))
    return package, declaration, meta


def answer(folder, unknown):
    task = ns.decode((folder/"task.json").read_bytes())
    rows = ns.decode((folder/"blank.json").read_bytes())
    if task["kind"] == "listen":
        assert all(set(r) == {"uid", "audio"} for r in task["rows"])
    for i, row in enumerate(rows):
        for k, options in task["fields"].items():
            row[k] = "yes" if options else "simulated"
        if task["kind"] == "judge":
            row["rival"] = "no"
        if task["kind"] == "window" and i < unknown:
            row["window_ok"] = "unknown"
    path = folder/"submit.json"
    tmp = folder/"draft"
    tmp.write_bytes(ns.encode(rows))
    tmp.rename(path)


def exercise(root, unknown):
    folder = root/"custodian"
    pin = ni.issue(synthetic(), folder)
    lanes = [unpack_lane(folder, i) for i in range(2)]
    assert len(lanes[0][2]["stages"]) == 29
    relay = root/"relay"
    works = [root/f"work{i}" for i in range(2)]
    deadline = time.monotonic()+35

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
                while not (stage/"READY").exists():
                    if futures[i].done():
                        futures[i].result()
                    pause(0)
                if i == 1:
                    while not (works[0]/"locked"/f"{j:02}.seal").exists():
                        pause(0)
                    assert not (works[0]/"inbox"/f"{j+1:02}").exists()
                answer(stage, unknown if i == 1 else 0)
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
    d = dict(listener="L", model="simulator", model_version="test1", process_id="sim", issue_nonce="1"*64,
             kind=ni.KIND, unseen_full_text=True, unseen_outputs=True, independent=True, direct_audio_input=True)
    d[field] = bad
    with pytest.raises(ValueError):
        validate_declaration(d)

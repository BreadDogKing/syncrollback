"""Generate an isolated, synthetic-only two-route drill. No production source path accepted."""
import argparse
from pathlib import Path
import math
import struct
import sys
import subprocess
import time
import os

from stage01.native_intake import issue
from stage01.native_session import unpack, decode, encode, seal, send, digest, MODE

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


def synthetic(root):
    root.mkdir(mode=0o700)
    panel = root/"simulated"
    pin = issue(fixtures(), panel, drill=True)
    seal(root/"DRILL_ONLY", pin.encode())
    for i in range(2):
        package = root/f"package{i}"
        package.mkdir()
        for name, blob in unpack((panel/f"lane_{i}.zip").read_bytes()).items():
            seal(package/name, blob)
        d = decode((package/"declaration.template.json").read_bytes())
        d.update(listener=f"sim{i}", process_id=f"simulation-{i}", model="simulator", model_version="v2",
                 direct_audio_input=True, independent=True, unseen_full_text=True, unseen_outputs=True)
        seal(root/f"sim{i}.json", encode(d))


def supervise(package, work, relay, declaration, logs):
    """Run outside any judging process. Never restart, clean, reissue or overwrite."""
    logs.mkdir(mode=0o700)
    with (logs/"session.log").open("xb") as out:
        child = subprocess.Popen([sys.executable, "-B", str(package/"native_session.py"),
                                  str(work), str(relay), str(declaration)], stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        seal(logs/"started.json", encode(dict(pid=child.pid, supervisor=os.getpid())))
        with (logs/"health.jsonl").open("x", buffering=1) as log:
            while child.poll() is None:
                log.write(encode(dict(at=time.time(), alive=True, pid=child.pid)).decode()+"\n")
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    continue
        seal(logs/"exit.json", encode(dict(exit_code=child.returncode, at=time.time())))
        return child.returncode


def mock(root, lane):
    """A synthetic bridge launches a new measurement process per serialized request."""
    check = (root/"DRILL_ONLY").read_text()
    if digest((root/"simulated/private.bin").read_bytes()) != check:
        raise ValueError("Synthetic package mismatch")
    stats = []
    work = root/f"work{lane}"
    deadline = time.monotonic()+900
    for j in range(29):
        batch, end = 0, 0
        count = sum((n-1)//15360 > j//2 for n in LENGTHS) if j < 26 else 21
        while end < count:
            folder = work/"inbox"/f"{j:02}"/f"batch-{batch:02}"
            while not (folder/"READY").exists():
                if time.monotonic() > deadline or (root/f"log{lane}/exit.json").exists():
                    raise RuntimeError("Drill interrupted")
                time.sleep(.05)
            binding = decode((folder/"binding.json").read_bytes())
            if binding["model"] != "simulator" or binding["start"] != end:
                raise ValueError("Only a simulated invocation is allowed")
            raw = (folder/"request.json").read_bytes()
            # A fresh process receives only one request on stdin, with no inherited conversation.
            result = subprocess.run([sys.executable, "-I", "-B", "-c", MEASURE], input=raw,
                                    stdout=subprocess.PIPE, check=True, timeout=60, env={})
            data = decode(result.stdout)
            answer = data.pop("answer")
            receipt = dict(call_id=data["simulation_id"], mode=MODE, fresh_process=True, direct_audio_input=True,
                           history_count=0, actual_model="simulator", actual_version="v2",
                           answer_sha256=digest(answer.encode()), binding=binding, transport_bytes=data["bytes"])
            stats.append(dict(stage=j, batch=batch, **data))
            send(folder, "submit.json", encode(dict(answer=answer, receipt=receipt)))
            end = binding["end"]
            batch += 1
    seal(root/f"metrics{lane}.json", encode(stats))


MEASURE = """
import base64, json, os, sys, uuid
raw=sys.stdin.buffer.read()
doc=json.loads(raw)
assert list(doc)==['contents'] and len(doc['contents'])==1 and len(raw)<=8*1024**2
parts=doc['contents'][0]['parts']
task=json.loads(parts[0]['text'])
wav=[base64.b64decode(x['inlineData']['data'],validate=True) for x in parts if 'inlineData' in x]
assert all(x[:4]==b'RIFF' for x in wav)
assert len(wav)==len(task['rows'])*(2 if task['kind']=='window' else 1)
rows=[dict(uid=r['uid'],**{k:'unknown' if v else 'synthetic-only' for k,v in task['fields'].items()})
      for r in task['rows']]
print(json.dumps(dict(bytes=len(raw),audio_bytes=sum(map(len,wav)),files=len(wav),pid=os.getpid(),
                      simulation_id=uuid.uuid4().hex,answer=json.dumps(rows))))
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("root", type=Path)
    mock_cmd = commands.add_parser("mock")
    mock_cmd.add_argument("root", type=Path)
    mock_cmd.add_argument("lane", type=int, choices=[0, 1])
    service = commands.add_parser("supervise")
    for name in ("package", "work", "relay", "declaration", "logs"):
        service.add_argument(name, type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        synthetic(args.root)
    elif args.action == "mock":
        mock(args.root, args.lane)
    else:
        sys.exit(supervise(args.package, args.work, args.relay, args.declaration, args.logs))

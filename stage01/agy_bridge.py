"""Run one local agy ACP stdio process per audio batch without API credentials."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid

from stage01.native_batches import MODE, acp_frame, log_evidence, reserved, validate_batch
from stage01.native_session import check, decode, digest, encode, seal, send, validate_answer


def frame(method, params, ident):
    return encode(dict(jsonrpc="2.0", id=ident, method=method, params=params))+b"\n"


def receive(proc, events, expected_id, session, deadline, updates, chunks, tool_ids):
    while True:
        try:
            event = decode(events.get(timeout=max(0, deadline-time.monotonic())))
        except queue.Empty as e:
            raise TimeoutError("ACP request timed out") from e
        check(isinstance(event, dict) and event.get("jsonrpc") == "2.0", "Malformed ACP")
        if event.get("method") == "session/update" and "id" not in event:
            p = event.get("params")
            check(isinstance(p, dict) and (session is None or p.get("sessionId") == session), "Cross-session update")
            update = p.get("update")
            check(isinstance(update, dict), "Malformed update")
            kind = update.get("sessionUpdate")
            check(kind not in ("tool_call", "tool_call_update"), "Tool calls are disabled")
            if kind == "agent_message_chunk":
                content = update.get("content", {})
                check(content.get("type") == "text" and isinstance(content.get("text"), str),
                      "Expected textual answer")
                chunks.append(content["text"])
            elif kind == "usage_update":
                updates.append(update)
            continue
        if "method" in event:
            if "id" in event:
                tool_ids.append(event["id"])
                proc.stdin.write(encode(dict(jsonrpc="2.0", id=event["id"],
                                             error=dict(code=-32601, message="Tools are disabled")))+b"\n")
                proc.stdin.flush()
            raise ValueError("Unexpected ACP server request")
        check("error" not in event and event.get("id") == expected_id and
              isinstance(event.get("result"), dict), "ACP call failed")
        return event["result"]


def call(proc, events, ident, method, params, timeout, session, updates, chunks, tool_ids):
    proc.stdin.write(frame(method, params, ident))
    proc.stdin.flush()
    return receive(proc, events, ident, session, time.monotonic()+timeout, updates, chunks, tool_ids)


def token_usage(result, updates):
    candidates = [result]
    if isinstance(result.get("_meta"), dict):
        candidates.append(result["_meta"])
    for update in updates:
        candidates.append(update)
        if isinstance(update.get("_meta"), dict):
            candidates.append(update["_meta"])
    values = []
    for source in candidates:
        for k in ("usage", "tokenUsage", "usageMetadata"):
            if isinstance(source.get(k), dict):
                values.append(source[k])
    values = [v for v in values if type(v.get("inputTokens")) is int and v["inputTokens"] > 0
              and type(v.get("outputTokens")) is int and v["outputTokens"] > 0]
    if not values:
        raise ValueError("ACP did not return positive inputTokens/outputTokens usage")
    return values[-1]


def acp_log(path):
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    ids = log_evidence(text)
    return text, ids


def invoke(request, binding, attempt, executable, timeout):
    attempt = attempt.resolve()
    attempt.mkdir(mode=0o700)
    work, gemini, log = (attempt/n for n in ("cwd", "gemini", "agy.log"))
    work.mkdir()
    gemini.mkdir()
    argv = [executable, "acp", "--stdio", "--gemini-dir", str(gemini),
            "--include-default-customizations=false", "--log-file", str(log)]
    env = {k: v for k, v in os.environ.items() if "API_KEY" not in k.upper()}
    events = queue.Queue()
    with (attempt/"stderr.log").open("xb") as err:
        proc = subprocess.Popen(argv, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, start_new_session=True, env=env)
        def reader():
            try:
                while line := proc.stdout.readline():
                    events.put(line)
            finally:
                events.put(b'{"sentinel":"eof"}')
        threading.Thread(target=reader, daemon=True).start()
        updates, chunks, tools = [], [], []
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        try:
            init = call(proc, events, 1, "initialize", dict(protocolVersion=1, clientCapabilities={},
                clientInfo=dict(name="syncrollback-stateless", version="1")), timeout,
                None, updates, chunks, tools)
            check(init["protocolVersion"] == 1 and
                  init["agentCapabilities"]["promptCapabilities"].get("audio") is True,
                  "ACP audio capability missing")
            new = call(proc, events, 2, "session/new", dict(cwd=str(work), mcpServers=[]), timeout,
                       None, updates, chunks, tools)
            session = new.get("sessionId")
            check(isinstance(session, str) and session.strip(), "ACP session missing")
            observed_id = (new.get("models") or {}).get("currentModelId")
            option = next((c for c in new.get("configOptions") or []
                           if c.get("category") == "model" or c.get("id") == "model"), None)
            current = option.get("currentValue") if option else observed_id
            thought = next((c.get("currentValue") for c in new.get("configOptions") or []
                            if c.get("id") == "thought_level"), None)
            if current != binding["model"]:
                if option:
                    reply = call(proc, events, 4, "session/set_config_option",
                                 dict(sessionId=session, configId=option["id"], value=binding["model"]),
                                 timeout, session, updates, chunks, tools)
                    current = next((c["currentValue"] for c in reply["configOptions"]
                                    if c["id"] == option["id"]), None)
            check(current == binding["model"], "Set declared model ID in ACP before starting")
            check(not chunks and not updates, "Unexpected history")
            request_frame = acp_frame(request, session)
            check(len(request) <= len(request_frame) <= 20*1024*1024, "ACP request byte range")
            seal(attempt/"frame.json", encode(dict(bytes=len(request_frame), sha256=digest(request_frame))))
            check(proc.stdin.write(request_frame) == len(request_frame), "Incomplete pipe write")
            proc.stdin.flush()
            result = receive(proc, events, 3, session, time.monotonic()+timeout, updates, chunks, tools)
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
            check(proc.returncode in (0, -15), "ACP exit failure")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    _, ids = acp_log(log)
    usage = token_usage(result, updates)
    check(result.get("stopReason") == "end_turn" and not tools, "Incomplete turn")
    projection = ("keyringAuth success\nstreamGenerateContent Trace: "+ids["trace"]+
                  " ResponseID: "+ids["response_id"])
    evidence = dict(transport="agy-acp-stdio-v1", session=session, runtime_model=current,
                    observed_model_id=observed_id, thought_level=thought, scanned=True,
                    agent=init.get("agentInfo"), tools=0, stopReason="end_turn", errors=[],
                    usage={k: usage[k] for k in ("inputTokens", "outputTokens")},
                    frame_sha256=digest(request_frame), raw_log_sha256=digest(log.read_bytes()),
                    ids=ids, log=projection, log_sha256=digest(projection.encode()))
    seal(attempt/"evidence.json", encode(evidence))
    return "".join(chunks), len(request_frame), evidence


def submit(folder, attempts, executable="agy", timeout=480):
    raw = (folder/"request.json").read_bytes()
    spec = decode((folder/"binding.json").read_bytes())
    check(not reserved(spec["model"]) and not reserved(spec["model_version"]), "Reserved model")
    check(digest(raw) == spec["request_sha256"] and len(raw) == spec["request_bytes"], "Changed request")
    task = decode(decode(raw)["contents"][0]["parts"][0]["text"])
    ident = uuid.uuid4().hex
    attempt = attempts/ident
    try:
        answer, size, evidence = invoke(raw, spec, attempt, executable, timeout)
        blob = answer.encode()
        seal(attempt/"answer.json", blob)
        receipt = dict(call_id=ident, mode=MODE, fresh_process=True, direct_audio_input=True,
                       history_count=0, actual_model=spec["model"], actual_version=spec["model_version"],
                       answer_sha256=digest(blob), binding=spec, transport_bytes=size, acp=evidence)
        validate_batch(spec, spec, receipt, blob, set())
        validate_answer(task, blob)
        check(not (folder/"accepted").exists(), "Already accepted")
        send(folder, "submit.json", encode(dict(answer=answer, receipt=receipt)))
        return ident
    except Exception as exc:
        if attempt.exists():
            seal(attempt/"failure.json", encode(dict(utc=time.time(), reason=type(exc).__name__)))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("attempts", type=Path)
    p.add_argument("--agy", default="agy")
    p.add_argument("--timeout", type=int, default=480)
    p.add_argument("--total", type=int, default=28800)
    args = p.parse_args()
    os.umask(0o077)
    binary = shutil.which(args.agy)
    check(binary is not None and args.timeout > 0 and args.total > 0, "Missing agy or timeout")
    args.attempts.mkdir(exist_ok=True, mode=0o700)
    end = time.monotonic()+args.total
    while not (args.work/"return.zip").exists():
        check(not (args.work/"failure.json").exists(), "Session stopped")
        check(time.monotonic() < end, "Bridge total timeout")
        for ready in sorted((args.work/"inbox").glob("*/batch-*/READY")):
            folder = ready.parent
            if (folder/"submit.json").exists() or (folder/"accepted").exists():
                continue
            print("SUBMITTED", folder.parent.name, folder.name,
                  submit(folder, args.attempts, str(Path(binary).resolve()), min(args.timeout, end-time.monotonic())),
                  flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main()

"""One independent inline-audio request per batch. Only a transport bridge sees a request."""
from __future__ import annotations

import base64
import hashlib
import json

LIMIT = 25_165_824
BUDGET = 8 * 1024 * 1024
MODE = "stateless_native_v2"
RULE = "557c24c8519473e6057f11e227adbed4d70ebd51093877a6e771221214600bdf"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def request(task, rows, files):
    prompt = canonical(dict(task, rows=rows)).decode()
    parts = [dict(text=prompt)]
    for row in rows:
        for name in ("audio", "context"):
            if name in row:
                blob = files[row[name]]
                parts.append(dict(text=row[name]))
                parts.append(dict(inlineData=dict(mimeType="audio/wav", data=base64.b64encode(blob).decode())))
    return canonical(dict(contents=[dict(role="user", parts=parts)]))


def split(task, files):
    """Measure serialized UTF-8 bytes including base64. Never split one stimulus pair."""
    start = 0
    rows = task["rows"]
    while start < len(rows):
        end = start+1
        data = request(task, rows[start:end], files)
        if len(data) > BUDGET:
            raise ValueError("Individual stimulus exceeds request budget")
        while end < len(rows):
            larger = request(task, rows[start:end+1], files)
            if len(larger) > BUDGET:
                break
            end, data = end+1, larger
        yield dict(start=start, end=end, request_sha256=sha(data), request_bytes=len(data), empty_session_bytes=len(acp_frame(data, ""))), data
        start = end


def binding(d, stage, b, index):
    return dict(model=d["model"], model_version=d["model_version"], issue_nonce=d["issue_nonce"],
                coordinator=d["process_id"], stage=stage, batch=index, **b)


def validate_batch(d, expected, receipt, raw, used):
    if not isinstance(receipt, dict):
        raise ValueError("Malformed batch receipt")
    call = receipt.get("call_id")
    if (not isinstance(call, str) or not call.strip() or call in used or
            receipt.get("mode") != MODE or receipt.get("history_count") != 0
            or type(receipt.get("history_count")) is not int or receipt.get("direct_audio_input") is not True
            or receipt.get("fresh_process") is not True or receipt.get("answer_sha256") != sha(raw)
            or canonical(receipt.get("binding")) != canonical(expected)
            or receipt.get("actual_model") != d["model"] or receipt.get("actual_version") != d["model_version"]
            or type(receipt.get("transport_bytes")) is not int
            or not expected["request_bytes"] <= receipt["transport_bytes"] <= LIMIT - 4*1024*1024):
        raise ValueError("Wrong batch, model, input, process, history or byte budget")
    response = check_evidence(receipt, expected)
    if ("response", response) in used:
        raise ValueError("Repeated upstream response")
    used.update((call, ("response", response)))


def reserved(model):
    import re
    return bool(re.search(r"(?i)(?:^|[^a-z])(?:simulator|simulated|synthetic|mock|dummy|test|fake|stub)(?:[^a-z]|$)",
                          model.strip()))


def acp_frame(raw, session):
    document = json.loads(raw)
    messages = document.get("contents")
    if not isinstance(messages, list) or len(messages) != 1:
        raise ValueError("One fresh prompt is required")
    parts = messages[0].get("parts")
    if not isinstance(parts, list) or not parts or not isinstance(parts[0].get("text"), str):
        raise ValueError("Missing batch task")
    task = json.loads(parts[0]["text"])
    check = task.get("rows")
    if not isinstance(check, list) or not check:
        raise ValueError("Empty batch")
    instruction = ("只按当前音频和题面判断，禁止使用工具。只返回 JSON 数组，按 rows 原顺序，"
                   "每项只含 uid 和 fields 所列全部键。选项用原文，其他填非空文字，听不清写未知。")
    blocks = [dict(type="text", text=instruction)]
    for part in parts:
        if "text" in part:
            blocks.append(dict(type="text", text=part["text"]))
            continue
        payload = part["inlineData"]
        if payload.get("mimeType") != "audio/wav" or not isinstance(payload.get("data"), str):
            raise ValueError("Unsupported media")
        base64.b64decode(payload["data"], validate=True)
        blocks.append(dict(type="audio", mimeType="audio/wav", data=payload["data"]))
    expected = len(task["rows"])*(2 if task.get("kind") == "window" else 1)
    if sum(b["type"] == "audio" for b in blocks) != expected:
        raise ValueError("Media count differs from rows")
    return canonical(dict(jsonrpc="2.0", id=3, method="session/prompt",
                          params=dict(sessionId=session, prompt=blocks))) + b"\n"


def log_evidence(log):
    import re
    if not isinstance(log, str):
        raise ValueError("ACP upstream error")
    lines = log.splitlines()
    auth_lines = [i for i, line in enumerate(lines) if re.search(r"keyringAuth|oauth.*success|success.*oauth", line, re.I)]
    stream_lines = [i for i, line in enumerate(lines) if re.search(r"streamGenerateContent", line, re.I)]
    if not auth_lines or not stream_lines:
        raise ValueError("Missing successful ACP authentication or streamGenerateContent")
    auth_at = auth_lines[-1]
    for i, line in enumerate(lines):
        if re.search(r"mediaresolve", line, re.I):
            raise ValueError("ACP upstream media error")
        if re.search(r"errorreport\.go", line, re.I):
            warmup = ("You are not logged into Antigravity" in line and i < auth_at)
            if not warmup:
                raise ValueError("ACP upstream error")
    if stream_lines[-1] < auth_at:
        raise ValueError("streamGenerateContent preceded successful authentication")
    if not re.search(r"trace(?:[ _-]?id)?", "\n".join(lines[stream_lines[-1]:]), re.I) or not re.search(r"response[ _-]?id", "\n".join(lines[stream_lines[-1]:]), re.I):
        raise ValueError("Missing stream Trace or ResponseID")
    ids = {}
    for key, pattern in (("trace", r"trace(?:[ _-]?id)?"), ("response_id", r"response[ _-]?id")):
        matches = re.findall(r'(?i)\b'+pattern+r'''["']?\s*(?:[:=]|\s)\s*["']?([a-z0-9._:/+-]{4,})''', log)
        if not matches or matches[-1].lower() in {"none", "null", "unknown"}:
            raise ValueError("Missing upstream "+key)
        ids[key] = matches[-1]
    return ids


def check_evidence(receipt, spec):
    evidence = receipt.get("acp")
    if not isinstance(evidence, dict) or evidence.get("transport") != "agy-acp-stdio-v1":
        raise ValueError("Path B evidence required")
    usage = evidence.get("usage")
    if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] <= 0
                                          for k in ("inputTokens", "outputTokens")):
        raise ValueError("Missing positive ACP usage")
    if (evidence.get("stopReason") != "end_turn" or type(evidence.get("tools")) is not int
            or evidence["tools"] != 0):
        raise ValueError("Incomplete turn or tool use")
    log = evidence.get("log")
    ids = log_evidence(log)
    if (evidence.get("scanned") is not True or evidence.get("log_sha256") != sha(log.encode()) or evidence.get("ids") != ids
            or not isinstance(evidence.get("session"), str) or not evidence["session"].strip()
            or receipt["transport_bytes"] != spec["empty_session_bytes"]+len(canonical(evidence["session"]))-2):
        raise ValueError("ACP log or frame size mismatch")
    import re
    if (evidence.get("errors") != [] or evidence.get("runtime_model") != receipt["actual_model"]
            or any(not re.fullmatch("[a-f0-9]{64}", str(evidence.get(k, "")))
                   for k in ("frame_sha256", "raw_log_sha256"))):
        raise ValueError("Missing ACP frame digest")
    return ids["response_id"]

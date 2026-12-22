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
        yield dict(start=start, end=end, request_sha256=sha(data), request_bytes=len(data)), data
        start = end


def binding(d, stage, b, index):
    return dict(model=d["model"], model_version=d["model_version"], issue_nonce=d["issue_nonce"],
                coordinator=d["process_id"], stage=stage, batch=index, **b)


def validate_batch(d, expected, receipt, raw, used):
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
    used.add(call)

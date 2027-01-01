"""Check NPU XCOMET-XL and preserve per-ID scores and raw error spans."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path


def pack_scores(records, scores, spans):
    if not records or len(records) != len(scores) or len(records) != len(spans):
        raise ValueError("XCOMET score or span coverage mismatch")
    result = {}
    for record, raw_score, errors in zip(records, scores, spans, strict=True):
        score = float(raw_score)
        if record["id"] in result or not math.isfinite(score) or not isinstance(errors, list):
            raise ValueError(f"Invalid XCOMET result: {record['id']}")
        boundary_spans = []
        character_spans = []
        for error in errors:
            start, end = error["start"], error["end"]
            if (type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(record["mt"])
                    or error["severity"] not in {"minor", "major", "critical"}):
                raise ValueError(f"Invalid XCOMET span for {record['id']}: {error}")
            if start == end:
                if not ((start == 0 and error.get("text") == "<s>")
                        or (end == len(record["mt"]) and error.get("text") == "</s>")):
                    raise ValueError(f"Unexpected empty XCOMET span for {record['id']}: {error}")
                boundary_spans.append(error)
            else:
                character_spans.append(error)
        result[record["id"]] = {"score": score, "error_spans": character_spans,
                                "boundary_token_spans": boundary_spans}
    return result


def write(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scripts.eval.score_session_comet import _configure_runtime

    _configure_runtime("npu", 1)
    from comet import load_from_checkpoint
    import torch

    if torch.npu.device_count() != 1:
        raise RuntimeError("A scoring worker must see exactly one NPU")
    raw = args.input.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    if not all(record["id"] and record["src"].strip() and record["ref"].strip() for record in records):
        raise ValueError("Each scoring row must have an ID, source, and reference")
    scorer = load_from_checkpoint(str(args.checkpoint), local_files_only=True)
    used_devices = set()

    def device_check(module, _inputs):
        device = next(module.parameters()).device.type
        if device != "npu":
            raise RuntimeError(f"XCOMET encoder is on {device}, not NPU")
        used_devices.add(device)

    handle = scorer.encoder.register_forward_pre_hook(device_check)
    try:
        scored = scorer.predict(
            [{key: record[key] for key in ("src", "mt", "ref")} for record in records],
            batch_size=2, gpus=1, progress_bar=False, num_workers=0, length_batching=False,
        )
    finally:
        handle.remove()
    if used_devices != {"npu"}:
        raise RuntimeError("No encoder forward ran on NPU")
    packed = pack_scores(records, list(scored.scores), list(scored.metadata.error_spans))
    write(args.output / "scores.json", packed)
    write(args.output / "summary.json", {
        "device": "npu", "npu_name": torch.npu.get_device_name(0),
        "checkpoint": str(args.checkpoint), "input_sha256": hashlib.sha256(raw).hexdigest(),
        "ids": list(packed), "empty_hypotheses": sum(not row["mt"].strip() for row in records),
        "error_span_count": sum(len(row["error_spans"]) for row in packed.values()),
        "boundary_token_span_count": sum(len(row["boundary_token_spans"]) for row in packed.values()),
    })
    print("XCOMET_XL_NPU_SMOKE_COMPLETE", len(packed), flush=True)


if __name__ == "__main__":
    main()

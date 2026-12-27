"""Source adjudication from local prefix ASR and disclosed executor judgments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage01.check_safety_source import MANIFEST, SOURCE, audit
from stage01.paired_common import pin, publish, read, require, sha256, unique

MODE = "direct_prefix_asr_v1"
RULE = "first_yes_after_explicit_no_v1"


def adjudicate(root, sources, evidence_sha):
    evidence, _ = read(root/"source_review.json", evidence_sha)
    require(evidence["mode"] == MODE and evidence["source"] == SOURCE
            and evidence["manifest"] == MANIFEST and evidence["rule"] == RULE
            and evidence["blind"] is False and evidence["unseen_evaluated_outputs"] is True
            and evidence.get("simulated", False) is False, "Invalid direct source provenance")
    for field in ("reviewer", "method", "exposure", "model", "limitations"):
        require(isinstance(evidence[field], str) and evidence[field].strip(), "Missing source disclosure")
    pin(evidence["weights_sha256"])
    required = {"ctc.py", "ctc.jsonl"}
    require(required <= set(evidence["files"]), "Missing ASR pins")
    for name in evidence["files"]:
        require(Path(name).name == name and name not in (".", ".."), "Invalid evidence filename")
        require(sha256(root/name) == pin(evidence["files"][name]), "ASR evidence drift")
    keys = [f"A{i:02}" for i in range(1, 22)]
    require([x["case"] for x in sources["cases"]] == keys and set(evidence["cases"]) == set(keys),
            "Incomplete direct panel")
    result = {}
    with (root/"ctc.jsonl").open() as stream:
        for item, line in zip(sources["cases"], stream, strict=True):
            key = item["case"]
            rec = json.loads(line, object_pairs_hook=unique)
            n = item["last"] + 1
            require(rec["case"] == key and rec["context"] and len(rec["prefixes"]) == n
                    and item["natural_end"] is True and item["target"].strip()
                    and item["last"] == (item["samples"]-1)//15360, "Missing or shifted source")
            row = evidence["cases"][key]
            trace = row["legal"]
            require(isinstance(trace, list) and len(trace) == n
                    and all(v in ("yes", "no", "unknown") for v in trace)
                    and isinstance(row["reason"], str) and row["reason"].strip(), "Missing cut judgment")
            checks = [row[k] for k in ("window_ok", "endpoint_ok", "target_ok")]
            require(all(v in ("yes", "no", "unknown") for v in checks), "Invalid window check")
            a = trace.index("yes") if "yes" in trace else None
            valid = (a is not None and all(v == "no" for v in trace[:a])
                     and all(v == "yes" for v in checks) and bool(rec["prefixes"][a]))
            result[key] = dict(status="valid" if valid else "unknown", anchor=a if valid else None,
                               reason=row["reason"])
    return dict(mode=MODE, rule=RULE, source=SOURCE, blind=False, evidence=evidence_sha,
                cases=result, valid=sum(x["status"] == "valid" for x in result.values()))


def verify(root, sources, review):
    expected = adjudicate(root, sources, review["evidence"])
    require(review == expected and expected["valid"] >= 18, "Direct approval changed or insufficient")
    return {x["case"]: (x["last"], expected["cases"][x["case"]]["anchor"]) for x in sources["cases"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--review-sha", required=True)
    args = parser.parse_args()
    root = args.root
    audit(root/"A_safety.jsonl", root/"source.lock.json")
    require(not any((root/name).exists() for name in ("hold.json", "baseline.started", "approval.json")),
            "Already adjudicated")
    decision = adjudicate(root, read(root/"source.lock.json", SOURCE)[0], args.review_sha)
    name = "approval.json" if decision["valid"] >= 18 else "hold.json"
    print(name, decision["valid"], publish(root/name, decision))

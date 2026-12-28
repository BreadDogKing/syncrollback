"""Public sufficient statistics with no recording keys, tokens, windows, or labels."""
from collections import defaultdict
import json

from archive import HERE, OLD, rows, dump

pred = json.loads((HERE/"private_anchor_predictions.json").read_text())
anchors = [r for r in rows(OLD/"anchors.jsonl") if r["status"] != "partial"]
heads = json.loads((HERE/"heads.json").read_text())
audit = json.loads((HERE/"split_audit.json").read_text())
output = dict(overlap={k:v for k,v in audit.items() if not k.endswith("sha256")}, heads={})
for key, h in heads.items():
    output["heads"][key] = {k:v for k,v in h.items() if k!="gates"}
    output["heads"][key]["calibration"] = [[r["kept"], r["n"]] for r in h["gates"]]
for group in ["current","history"]:
    table = defaultdict(lambda:[0]+[0]*len(pred))
    for i, r in enumerate(anchors):
        if r["status"] == group:
            bucket = table[r["talk"]]
            bucket[0] += 1
            for k, p in enumerate(pred.values(), 1):
                bucket[k] += p[i][0]
    output[group] = [table[t] for t in sorted(table)]
output["coverage"] = json.loads((HERE/"coverage_r4.json").read_text())
dump("archive_summary_r4.json", output)


# Current reviewed D_dev intake status only. Source labels, aliases and talk IDs stay controlled.
repair = json.loads((HERE/"split_audit_candidate_public.json").read_text())
(HERE/"split_audit_candidate_public.json").write_text(
    json.dumps(repair, indent=2) + "\n"
)

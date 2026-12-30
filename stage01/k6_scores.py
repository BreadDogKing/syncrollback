"""Group-only aggregation. Missing references have no XCOMET target."""
from collections import Counter
from statistics import mean


def grouped_scores(groups):
    out = {}
    exclusions = Counter()
    kept = []
    for row in groups:
        if not row["ref"]:
            exclusions["ref_null"] += 1
        elif any(row.get(m) is None for m in ("xl", "xxl")):
            exclusions["missing_pair"] += 1
        else:
            kept.append(row)
    for col, other in (("hyp", "ref"), ("ref", "mt")):
        null = [r for r in groups if not r["mt" if col == "hyp" else "ref"]]
        out[col + "_null"] = len(null)
        out[col + "_null_chars"] = sum(len("".join(r[other].split())) for r in null)
    out.update(common_groups=len(kept), excluded=dict(exclusions))
    weights = [len("".join(r["ref"].split())) for r in kept]
    for m in ("xl", "xxl"):
        out[m] = mean(r[m] for r in kept) if kept else None
        for suffix, predicate in (("_empty_zero", bool), ("_nonbody_zero", lambda t: any(c.isalnum() for c in t))):
            out[m + suffix] = mean(r[m] if predicate(r["mt"]) else 0. for r in kept) if kept else None
        out[m + "_ref_weighted"] = (sum(r[m] * w for r, w in zip(kept, weights)) / sum(weights)
                                    if sum(weights) else None)
    return out

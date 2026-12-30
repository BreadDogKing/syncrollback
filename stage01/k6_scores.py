"""Paired group scores. Character weights exclude whitespace."""
from collections import Counter
from math import isfinite
from numbers import Real
from statistics import mean


def grouped_scores(groups):
    rows = list(groups)
    exclusions = Counter()
    kept = []
    for row in rows:
        for key in ("ref", "mt"):
            if not isinstance(row[key], str):
                raise ValueError(f"Expected text for {key}")
        if row["ref"].isspace():
            raise ValueError("Whitespace-only reference has zero weight")
        for m in ("xl", "xxl"):
            value = row.get(m)
            if value is not None and (isinstance(value, bool) or not isinstance(value, Real)
                                      or not isfinite(value)):
                raise ValueError(f"Invalid {m} score")
        if not row["ref"]:
            exclusions["ref_null"] += 1
        elif any(row.get(m) is None for m in ("xl", "xxl")):
            exclusions["missing_pair"] += 1
        else:
            kept.append(row)

    out = dict(input_groups=len(rows), kept=len(kept), common_groups=len(kept),
               excluded=dict(exclusions))
    for col, key, other in (("hyp", "mt", "ref"), ("ref", "ref", "mt")):
        null = [r for r in rows if not r[key]]
        out[col + "_null"] = len(null)
        out[col + "_null_chars"] = sum(len("".join(r[other].split())) for r in null)

    weights = [len("".join(r["ref"].split())) for r in kept]
    total = sum(weights)
    for m in ("xl", "xxl"):
        values = [r[m] for r in kept]
        body = [r[m] if any(c.isalnum() for c in r["mt"]) else 0. for r in kept]
        out[m + "_empty_zero"] = mean(r[m] if r["mt"] else 0. for r in kept) if kept else None
        for key, scores in ((m, values), (m + "_nonbody_zero", body)):
            out[key] = mean(scores) if kept else None
            out[key + "_ref_weighted"] = (sum(s * w for s, w in zip(scores, weights)) / total
                                           if kept else None)
    return out

"""Score strategy-blind bilingual judgments after joining on source word identities."""
from __future__ import annotations

from collections import Counter, defaultdict
import re

import numpy as np


def parse_judgment(code: str, commits: list[str], observe: int) -> dict:
    """Reviewers enter one-based turns. Stored outcomes use zero-based turn indices."""
    m = re.fullmatch(r"(u|m|[1-9][0-9]*)(?:w([1-9][0-9]*))?(?:d([1-9][0-9]*))?([cl])?", code)
    if not m or not 0 <= observe < len(commits):
        raise ValueError("Invalid turn annotation")
    first, error, repeat, conflict = m.groups()
    if first == "u" and code != "u" or conflict=="c" and not error or conflict=="l" and not first.isdigit():
        raise ValueError("Inconsistent uncertainty or conflict")
    correct, wrong, double = (int(i)-1 if i and i.isdigit() else None for i in (first,error,repeat))
    if any(i is not None and (i>=len(commits) or not commits[i].strip()) for i in (correct,wrong,double)):
        raise ValueError("Annotation refers to an empty or nonexistent turn")
    if double is not None and (correct is None or double<correct):
        raise ValueError("Repetition must follow an expression")
    conflicted = conflict == "c"
    lost = conflict == "l"
    final_correct = correct is not None and not conflicted and not lost
    return dict(known=first!="u", correct=correct, wrong=wrong, double=double,
                conflict=conflicted, lost=lost, final=final_correct,
                timely=correct is not None and correct<=observe and final_correct,
                late=final_correct and correct > observe)


def outcome_counts(judgments: list[dict]) -> dict[str, int]:
    """Count exclusive sentence-final outcomes separately from nonexclusive events.

    Preserve the archived annotation schema. The loss flag counts as a final omission
    even if a separate wrong expression occurred earlier.
    """
    known = [j for j in judgments if j["known"]]
    counts = Counter()
    for j in known:
        if j["final"]:
            counts["final_correct"] += 1
        elif j["conflict"] or (j["wrong"] is not None and not j["lost"]):
            counts["final_wrong"] += 1
        else:
            counts["final_missed"] += 1
        counts["first_wrong"] += int(j["wrong"] is not None)
        counts["double"] += int(j["double"] is not None)
    keys = ("final_correct", "final_wrong", "final_missed", "first_wrong", "double")
    return dict(n_scorable=len(known), unknown=len(judgments) - len(known),
                **{key: counts[key] for key in keys})


def paired(items: list[dict], *, arm="c2", control="fixed", outcome="timely",
           bootstrap=False, seed=20261215) -> dict:
    """Resample whole talks and compute the difference of paired word proportions."""
    counts = Counter()
    talks = defaultdict(lambda: [0,0,0])
    ids = set()
    for row in items:
        key = row["id"],row["word"]
        if key in ids:
            raise ValueError("Repeated source target")
        ids.add(key)
        a,b = row["judgments"][arm],row["judgments"][control]
        if not (a["known"] and b["known"]):
            counts["unknown"] += 1
            continue
        x,y = a[outcome],b[outcome]
        counts["both" if x and y else "win" if x else "loss" if y else "neither"] += 1
        t = talks[row["talk"]]
        t[0] += 1
        t[1] += int(x and not y)
        t[2] += int(y and not x)
    n = len(items)-counts["unknown"]
    report = {k:counts[k] for k in ("both","win","loss","neither","unknown")}
    report.update(n=n,talks=len(talks),delta=(counts["win"]-counts["loss"])/n if n else None)
    if bootstrap and n:
        sample = np.asarray(list(talks.values()),dtype=np.int64)
        draws = np.random.default_rng(seed).integers(len(sample),size=(10000,len(sample)))
        den,win,loss = sample[draws].sum(axis=1).T
        report.update(ci=np.quantile((win-loss)/den,[.025,.975]).tolist(), by_talk=dict(talks))
    return report


def stratify(items: list[dict]) -> dict:
    partitions = {
        "coverage": ("both","gain","loss","neither"),
        "required": ("1-8","9-35",">35"),
        "duration": ("short","long"),
        "quota": ("enough","shortfall"),
        "edge": ("strict","near_onset","near_offset","both"),
    }
    result = {}
    for key,values in partitions.items():
        pool = items if key=="edge" else [x for x in items if x["edge"]=="strict"]
        if any(x[key] not in values for x in pool):
            raise ValueError("Incomplete strata")
        result[key] = {}
        for value in values:
            group = [x for x in pool if x[key]==value]
            result[key][value] = {outcome:paired(group,outcome=outcome) for outcome in ("timely","final")}
    return result

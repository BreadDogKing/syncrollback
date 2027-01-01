"""Paired development measures. Resample talks, never individual turns."""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np


def teacher_summary(records, repeats=2000, seed=20261229):
    groups = defaultdict(lambda: defaultdict(list))
    talks = defaultdict(set)
    for sample in records:
        split, talk = sample["split"], sample["talk"]
        talks[split].add(talk)
        turns = sample["turns"]
        for i, row in enumerate(turns):
            keys = ["all"]
            if i == 0:
                keys.append("initial")
            if i == len(turns)-1:
                keys.append("final")
            if 0 < i < len(turns)-1:
                keys.append(("T" if turns[i-1]["n"] else "E") + ("T" if row["n"] else "E"))
            for key in keys:
                groups[split, key][talk].append(row)
    result = {}
    for (split, key), by_talk in sorted(groups.items()):
        stats = []
        for talk in sorted(talks[split]):
            rows = by_talk[talk]
            body = [r for r in rows if r["n"]]
            stats.append([len(rows), len(body), sum(r["n"] for r in rows),
                          sum(r["p"] for r in rows), sum(r["eos"] for r in rows),
                          sum(r["eos"] for r in body), sum(r["action"] for r in body),
                          sum(r["condition"] for r in body), sum(r["ce"] for r in body),
                          sum(r["first"] for r in rows), sum(r["end_ce"] for r in rows)])
        values = np.asarray(stats, dtype=np.float64)
        total = values.sum(axis=0)
        indices = np.random.default_rng(seed).integers(len(stats), size=(repeats, len(stats)))
        draws = values[indices].sum(axis=1)
        out = dict(turns=int(total[0]), body_turns=int(total[1]), tokens=int(total[2]),
                   talks=len(talks[split]), contributing_talks=sum(bool(x[0]) for x in stats),
                   eos_count=int(total[4]), false_eos_count=int(total[5]))
        for name, top, den in (("p_eos", 3, 0), ("eos_rate", 4, 0), ("false_eos_rate", 5, 1),
                               ("speak_ce", 6, 1), ("conditional_first_ce", 7, 1),
                               ("body_ce", 8, 2), ("first_ce", 9, 0), ("end_ce", 10, 0)):
            selected = draws[draws[:, den] > 0]
            out[name] = None if not total[den] else dict(
                value=total[top]/total[den], valid=len(selected),
                ci95=np.quantile(selected[:, top]/selected[:, den], [.025, .975]).tolist())
        result[split + "/" + key] = out
    return dict(groups=result, repeats=repeats, seed=seed)


def latency(seq, reference, samples):
    from omnisteval.data import Instance
    from omnisteval.scoring import LAALScorer
    duration = samples/16
    def chars(s):
        return "".join(s.split())
    times = [z["end_sample"]/16 for z in seq for _ in chars(z["accepted_text"])]
    progress = [0.] + [z["end_sample"]/16 for z in seq
                       if any(ch.isalnum() for ch in z["accepted_text"])] + [duration]
    text = "".join(z["accepted_text"] for z in seq)
    laal = None
    if times:
        item = Instance(prediction=chars(text), reference=chars(reference), latency_unit="char",
                        source_length=duration, emission_cu=times)
        laal = float(LAALScorer().compute(item))
    return dict(text=text, laal=laal, longest_gap=max(y-x for x, y in zip(progress, progress[1:])),
                old=sum(t["old"] for t in seq), valid_frames=sum(t["frames"] for t in seq),
                draft_frames=sum(t["draft"] for t in seq), empty=sum(not t["ids"] for t in seq),
                capped=sum(t["reason"] in ("max_tokens", "end_of_stream") for t in seq))


def dev_totals(rows):
    counts = Counter(r["label"] for r in rows)
    if not rows or set(counts) - set("CDBXM"):
        raise ValueError("Missing development judgment")
    timed = [r["laal"] for r in rows if r["laal"] is not None]
    return dict(n=len(rows), clean=counts["C"], covered=sum(counts[k] for k in "CDB"),
                duplicate=counts["D"], conflict=counts["B"], wrong=counts["X"], missing=counts["M"],
                laal=mean(timed) if timed else None, laal_n=len(timed),
                longest_gap=max(r["longest_gap"] for r in rows),
                **{k: sum(r[k] for r in rows) for k in ("old", "valid_frames", "draft_frames", "empty", "capped")})


def benchmark(rows, scores):
    from omnisteval.data import Instance
    from omnisteval.scoring import LAALScorer
    from sacrebleu.metrics import BLEU, CHRF
    refs, hyps, timings, xl = [], [], [], []
    spans = Counter()
    total = Counter()
    for r in rows:
        event = r["instance"]
        s = scores[r["key"]]
        xl.append(s["score"])
        for span in s["error_spans"]:
            spans[span["severity"]] += 1
        total["special_boundary_spans"] += len(s["boundary_token_spans"])
        hyps.append(event["prediction"])
        refs.append(r["ref"])
        if event["delays"]:
            data = Instance(prediction=event["prediction"], reference="".join(r["ref"].split()),
                            latency_unit="char", source_length=event["source_length"],
                            emission_cu=event["delays"], emission_ca=event["elapsed"])
            timings.append([LAALScorer(computation_aware=ca).compute(data) for ca in [False, True]])
        for t in r["turns"]:
            total["turns"] += 1
            total["empty"] += not t["accepted_ids"]
            total["old"] += t["actual_resubmitted_old_frames"]
            total["draft"] += t["llm_draft_frames"]
            total["cuts"] += not t["is_final_turn"]
            total["empty_nonfinal"] += not t["is_final_turn"] and not t["accepted_ids"]
            total["capped"] += t["stop_reason"] != "eos"
    return dict(n=len(rows), bleu=BLEU(tokenize="zh", effective_order=True).corpus_score(hyps,[refs]).score,
                chrf=CHRF().corpus_score(hyps,[refs]).score, xcomet_xl=mean(xl),
                spans=dict(spans), span_count=sum(spans.values()), latency_n=len(timings),
                laal=mean(x[0] for x in timings) if timings else None,
                ca_laal=mean(x[1] for x in timings) if timings else None,
                empty_rate=total["empty"]/total["turns"], old_mean=total["old"]/total["cuts"], **total)

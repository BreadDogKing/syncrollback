"""Closed-loop acoustic policies on real rolling Whisper windows."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable

import torch

from proposed_modules.word_completeness_probe import extract_tail_boundary_candidates
from stage01.causal_boundaries import CAP, CHUNK, FRAME, acoustic_plan, coverage, fixed_quota


def suffix(windows, cursor, end, old):
    start = cursor - old * FRAME
    origin = max(0, start - 240000)
    total_frames = max(1, round((end-origin)/FRAME))
    first = round((start-origin)/FRAME)
    length = max(1, total_frames-first)
    if total_frames <= first and old == 0:
        raw = windows[end, origin, "fresh"]
    else:
        raw = windows[end, origin][-length:]
    if len(raw) != length or length < old or not torch.isfinite(raw).all():
        raise ValueError("Invalid causal window")
    return raw, origin, start, origin + first*FRAME


@torch.inference_mode()
def decision(probe, raw, policy="probe", vad_frames=0, *, trigger=0.5, margin=1, diagnostics=False):
    if not 0 <= trigger <= 1 or not 0 <= vad_frames <= CAP:
        raise ValueError("Invalid trigger or VAD length")
    p, u, a = (x[0] for x in probe.predict_probs(raw.unsqueeze(0)))
    if not torch.isfinite(torch.stack([p, u, a])).all():
        raise ValueError("Invalid probabilities")
    vad = bool(a[-1] >= (trigger if policy in ("vad", "onset") else .5))
    details = {}
    if policy == "vad":
        plan = dict(planned=vad_frames if vad else 0, peak=None)
    elif policy in ("probe", "onset"):
        info = extract_tail_boundary_candidates(
            p, u if policy == "probe" else a, a, max_subword_holdback_frames=CAP,
            conv_margin_frames=margin, unfinished_cut_threshold=trigger,
            unfinished_start_threshold=trigger if policy == "probe" else None,
            speech_active_threshold=0.5
        )
        plan = acoustic_plan(info, len(raw), margin=margin)
        if diagnostics:
            details = dict(candidates=[(x.frame_idx, float(x.confidence)) for x in info.candidates],
                           activity=float(a[-1]))
    else:
        raise ValueError("Unknown detector")
    return dict(**plan, **details, vad=vad, edge=float(u[-1]))


def replay(records: list, get_windows: Callable, probe, policy="probe", *, total=0, vad_frames=0,
           trigger=0.5, margin=1, diagnostics=False, mfa_cap=CAP):
    if not 0 <= mfa_cap <= CAP:
        raise ValueError("MFA cap outside available windows")
    rows = []
    n = sum(len(r["cuts"]) for r in records)
    for rec in records:
        windows = get_windows(rec)
        old = 0
        for i, cursor in enumerate(range(0, rec["samples"], CHUNK)):
            end = min(cursor + CHUNK, rec["samples"])
            raw, origin, start, raw_start = suffix(windows, cursor, end, old)
            if i:
                last = rows[-1]
                received, remainder = divmod(cursor-start, FRAME)
                if (last["planned"] != received or last["cut"] != cursor or remainder
                        or raw_start != start or received > len(raw)):
                    raise ValueError("Planned and received tail mismatch")
                cov = coverage(last, cursor, start, cursor)
                last.update(received=received, received_start=start, coverage=cov,
                            selected_tail_full_coverage=cov == "full",
                            next_encoder_start=origin, next_raw_start=raw_start,
                            next_frames=len(raw), final_receipt=end == rec["samples"])
            if end == rec["samples"]:
                break
            ref = rec["cuts"][i]
            if ref["cut"] != end or len(raw) != 48+old or raw_start != start:
                raise ValueError("Physical cut mismatch")
            if policy == "fixed":
                plan = dict(planned=fixed_quota(len(rows), total, n), peak=None)
            elif policy == "mfa":
                plan = dict(planned=min(mfa_cap, ref["required"]), peak=None)
            else:
                plan = decision(probe, raw, policy, vad_frames, trigger=trigger, margin=margin,
                                diagnostics=diagnostics)
            peak = plan["peak"]
            rows.append(dict(**ref, **plan, id=rec["id"], talk_id=rec["id"].rsplit("_", 1)[0],
                             encoder_start=origin, slice_start=start, frames=len(raw),
                             whisper_left_context=start-origin, carried_samples=old*FRAME,
                             peak_sample=None if peak is None else start+peak*FRAME))
            old = plan["planned"]
    if len(rows) != n or (policy == "fixed" and sum(x["received"] for x in rows) != total):
        raise ValueError("Incomplete replay or unmatched budget")
    return rows


def summary(rows, strict=True):
    positives = [x for x in rows if x["main"] or (not strict and x["category"] == "word")]
    negatives = [x for x in rows if x["category"] in ("boundary", "silence")]
    hit = [x for x in positives if x["planned"]]
    errors = [abs(x["start"]-x["peak_sample"])/16 for x in hit if x["peak"] is not None]
    tp = len(hit)
    fp = sum(x["planned"] > 0 for x in negatives)
    counts = Counter(x["coverage"] for x in positives)
    feasible = sum(x["required"] <= CAP for x in positives)
    total = sum(x["received"] for x in rows)

    def div(a, b):
        return a/b if b else None

    result = dict(positive=len(positives), negative=len(negatives), tp=tp, fp=fp,
                  fn=len(positives)-tp, tn=len(negatives)-fp, precision=div(tp, tp+fp),
                  recall=div(tp, len(positives)), f1=div(2*tp, tp+fp+len(positives)),
                  coverage={k: counts[k] for k in ("full", "partial", "none")},
                  full=div(counts["full"], len(positives)), feasible=feasible,
                  feasible_full=div(counts["full"], feasible), peak_hits=len(errors),
                  peak_mae=div(sum(errors), len(errors)), fallback=sum(x.get("fallback", False) for x in rows),
                  cap=sum(x["received"] == CAP for x in rows), over_cap=sum(x["received"] > CAP for x in rows),
                  total=total, cuts=len(rows), budget=div(total, len(rows)),
                  final_frames=sum(x["received"] for x in rows if x.get("final_receipt")))
    for kind in ("boundary", "silence"):
        group = [x for x in negatives if x["category"] == kind]
        k = sum(x["planned"] > 0 for x in group)
        result[kind] = dict(retained=k, n=len(group), rate=div(k, len(group)))
    return result


def paired_estimates(rows, reference, seed=20261214):
    import numpy as np

    by_talk = defaultdict(lambda: [0, 0, 0])
    for a, b in zip(rows, reference, strict=True):
        if (a["id"], a["cut"], a["main"]) != (b["id"], b["cut"], b["main"]):
            raise ValueError("Mismatched cuts for paired estimation")
        tally = by_talk[a["talk_id"]]
        if a["main"]:
            tally[0] += 1
            tally[1] += int(a["planned"] > 0) - int(b["planned"] > 0)
            tally[2] += int(a["coverage"] == "full") - int(b["coverage"] == "full")
    groups = np.array(list(by_talk.values()))
    rng = np.random.default_rng(seed)
    stats = groups[rng.integers(len(groups), size=(10000, len(groups)))].sum(axis=1)
    delta = stats[stats[:, 0] > 0]
    sums = groups.sum(axis=0)
    result = {}
    for i, key in enumerate(("recall", "full"), 1):
        result[key] = dict(point=float(sums[i]/sums[0]),
                           ci=np.quantile(delta[:, i]/delta[:, 0], [.025, .975]).tolist())
    return result, dict(by_talk)

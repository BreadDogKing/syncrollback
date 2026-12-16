"""Controlled D_dev preparation. No model calls, strategy names or full future audio in blind forms."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import wave

from stage01.causal_boundaries import fixed_quota


def fixed_schedules(receipts, groups):
    """Derive separate schedules from actual next-turn receipts including the last turn."""
    result = {}
    for arm in ("probe_only", "semantic_only", "sync_holdback_no_trunc", "sync_rollback_full"):
        records = receipts[arm]
        if set(records) != set(groups):
            raise ValueError("Incomplete dynamic arm")
        schedules = {}
        for group in sorted(set(groups.values())):
            ids = sorted(k for k, v in groups.items() if v == group)
            total = cuts = 0
            for key in ids:
                turns = records[key]
                if (not turns or not turns[-1]["is_final_turn"] or turns[-1]["R_frames"]
                        or any(t["is_final_turn"] for t in turns[:-1])
                        or [t["actual_resubmitted_old_frames"] for t in turns] !=
                        [0]+[t["R_frames"] for t in turns[:-1]]):
                    raise ValueError("Unbalanced old-frame receipts")
                cuts += len(turns)-1
                total += sum(t["actual_resubmitted_old_frames"] for t in turns)
            offset = 0
            for key in ids:
                count = len(records[key])-1
                schedules[key] = [fixed_quota(i, total, cuts) for i in range(offset, offset+count)]
                offset += count
            if sum(sum(schedules[k]) for k in ids) != total:
                raise ValueError("Fixed allocation drift")
        result["Fixed@"+arm] = schedules
    return result


def validate_calibration(folds, records):
    """Require each evaluation fold to be absent from every fitted parameter's training data."""
    if len(folds) != 40 or sorted(folds.values()) != sorted(list(range(5))*8):
        raise ValueError("Expected five talk folds of eight")
    if set(records) != set(range(5)):
        raise ValueError("Missing fold calibration")
    for fold, row in records.items():
        train = {t for t, k in folds.items() if k != fold}
        if set(row["fit_talks"]) != train or len(row["fit_talks"]) != len(train):
            raise ValueError("Fold leakage")
        if not (0 <= row["low"] <= 1 and 0 <= row["high"] and 0 <= row["tau_commit"] <= 1):
            raise ValueError("Invalid threshold")


def history_packet(records, audio, dest, *, seed):
    """records[anonymous source code][private arm] contains consecutive runner audit rows."""
    dest = Path(dest)
    dest.mkdir(mode=0o700, exist_ok=False)
    public = dest/"blind"
    public.mkdir(mode=0o700)
    index = defaultdict(list)
    for code, arms in records.items():
        for key, turns in arms.items():
            history = []
            for i, row in enumerate(turns):
                cut = row["end_sample"]
                if row["turn_idx"] != i or cut <= 0 or (i and cut <= turns[i-1]["end_sample"]):
                    raise ValueError("Invalid turn order")
                current = row["accepted_text"]
                index[code, cut, tuple(history), current].append((key, i))
                history.append(current)
    cases = list(index)
    random.Random(seed).shuffle(cases)
    mapping, forms = {}, []
    for number, item in enumerate(cases):
        code, cut, previous, current = item
        alias = f"H{number:06d}"
        with wave.open(str(audio[code])) as src:
            if src.getparams()[:3] != (1, 2, 16000) or cut > src.getnframes():
                raise ValueError("Bad prefix")
            pcm = src.readframes(cut)
        if len(pcm) != cut*2:
            raise ValueError("Truncated prefix")
        with wave.open(str(public/(alias+".wav")), "wb") as dst:
            dst.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            dst.writeframes(pcm)
        mapping[alias] = dict(code=code, links=index[item], pcm_sha256=sha256(pcm).hexdigest())
        forms.append(dict(case_id=alias, audio=alias+".wav", history=list(previous),
                          current=current, missing=[], premature=[], repeated=[],
                          empty_category=None, notes="", status="PENDING"))
    for r in (1, 2):
        order = list(forms)
        random.Random(seed+r).shuffle(order)
        (public/f"reader{r}.json").write_text(json.dumps(order, ensure_ascii=False, indent=2))
    (dest/"private_key.json").write_text(json.dumps(mapping))
    return len(forms)

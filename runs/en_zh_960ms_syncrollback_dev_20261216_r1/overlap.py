"""Recompute C2 window overlap and both complete TS rankings."""
from collections import Counter, defaultdict
import json

import numpy as np

from archive import HERE, MIX, C2, digest, dump, rows


def main():
    queue = C2 / "queue.jsonl"
    assert digest(queue) == json.loads((C2/"inventory.json").read_text())["queue_sha"]
    asr = {r["id"] for p in (C2/"screen_r1/npu_run").glob("asr*.jsonl") for r in rows(p)}
    records = defaultdict(list)
    for r in rows(C2/"verified.jsonl"):
        records[r["id"]].append(r["arm"])
    assert set(records) == {r["id"] for r in rows(C2/"locked/manifest.jsonl")} <= asr
    assert {r["id"] for r in rows(queue)} == asr
    windows = defaultdict(list)
    for r in rows(queue):
        start = round(16000*r["offset_sec"])
        windows[r["talk"]].append((start, start+r["samples"], r["id"]))
    panel = rows(MIX/"panel.jsonl")
    scores = {r["pair_index"]: r for r in rows(MIX/"merged_scores.jsonl")}
    assert len(scores) == len(panel) == len({r["pair_index"] for r in panel}) == 1541
    overlap, all_ts, clean_ts = [], [], []
    for r in panel:
        s = scores[r["pair_index"]]
        assert all(s[k] == r[k] for k in ("talk_id", "sentence_id", "pcm_sha256"))
        a, b = r["offset_sample"], r["offset_sample"] + r["num_samples"]
        matches = [dict(id=u, start=x, end=y, decode=sorted(records.get(u, [])))
                   for x, y, u in windows[r["talk_id"]] if a < y and x < b]
        tag = "decode" if any(m["decode"] for m in matches) else "asr_only" if matches else "clean"
        assert tag == r["c2"]
        all_ts.append(s["readback_scores"])
        if matches:
            overlap.append(dict(pair=r["pair_index"], talk=r["talk_id"], start=a, end=b,
                                status=tag, matches=matches))
        else:
            clean_ts.append(s["readback_scores"])
    assert Counter(r["status"] for r in overlap) == {"decode": 30, "asr_only": 16}
    dump("private_overlap.json", overlap)
    excluded = sorted({r["talk"] for r in overlap})
    full = sorted({r["talk_id"] for r in panel})
    dump("private_exclude_talks.json", dict(overlap=excluded, all_mixed=full))
    for data in (all_ts, clean_ts):
        values = np.mean(data, axis=0, dtype=np.float64)
        order = sorted(range(len(values)), key=lambda h: (-values[h], h))
        assert len(order) == 1152 and np.all((0 <= values) & (values <= 1))
        table = ["rank\tlayer\thead\tmean_ts"] + [
            f"{j+1}\t{h//32}\t{h%32}\t{values[h]:.12f}" for j, h in enumerate(order)]
        path = HERE/f"ranking_{len(data)}.tsv"
        body = "\n".join(table)+"\n"
        if path.exists():
            assert path.read_text() == body
        else:
            with path.open("x") as out:
                out.write(body)
        print(len(data), [divmod(h, 32) for h in order[:8]])
    dump("split_audit.json", dict(stage="1", mixed=1541, mixed_talks=len(full), clean=1495,
         overlap=46, decode=30, asr_only=16, overlap_talks=len(excluded), independent_dev=None,
         exclusions_sha256=digest(HERE/"private_exclude_talks.json"),
         windows_sha256=digest(HERE/"private_overlap.json"),
         sha256={p.name:digest(p) for p in (queue, C2/"verified.jsonl", MIX/"panel.jsonl", MIX/"merged_scores.jsonl")}))
    print("overlap talks", len(excluded))


if __name__ == "__main__":
    main()

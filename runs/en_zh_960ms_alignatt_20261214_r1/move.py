import sys
from pathlib import Path
from collect import autocast_context, forced, save, load_model, pcm, read, torch, np


def capture(m, w, fixed=None):
    # Visible waveform only, full padding retained by the feature extractor.
    w = w.astype("float32")
    if fixed is not None:
        w = (w - fixed.mean()) / np.sqrt(fixed.var() + 1e-7)
    feat = m.feature_extractor(
        w, sampling_rate=16000, return_tensors="pt", do_normalize=fixed is None
    ).input_features
    n = max(1, round(len(w) / 320))
    assert n <= 1500 and len(m.speech_encoder.layers) == 32
    layers = {}

    def record(i):
        def hook(mod, inp, out):
            layers[i] = out[0][:, :n] if i else torch.nn.functional.gelu(out.transpose(1, 2)[:, :n])

        return hook

    handles = [m.speech_encoder.conv2.register_forward_hook(record(0))]
    handles.extend(m.speech_encoder.layers[i - 1].register_forward_hook(record(i)) for i in (8, 16, 24, 32))
    try:
        with autocast_context(m.device, m.dtype):
            h = m.speech_encoder(input_features=feat.to(m.device, m.dtype)).last_hidden_state
            emb = m.speech_adapter(h[:, :n].contiguous()).to(m.dtype)
    finally:
        for handle in handles:
            handle.remove()
    layers["adapter"] = emb
    return {k: v[0].cpu().float() for k, v in layers.items()}, emb, feat[0, :, : 2 * n].numpy()


def metrics(a, b):
    da = (a - b).norm(dim=1) / a.norm(dim=1).clamp_min(1e-10)
    d = (1 - torch.nn.functional.cosine_similarity(a, b)).clamp_min(0)
    d[da == 0] = 0
    return d.numpy(), da.numpy()


def response(orig, alt, s, e):
    rows = {}
    for k, a in orig.items():
        d, l = metrics(a, alt[k])
        u = np.arange(len(d)) * 320
        dist = np.maximum(0, np.maximum(s - u, u - e))
        scores = []
        for width in [0, 640, 1280, 2560]:
            mask = (s - width <= u) & (u < e + width)
            part = float(d[mask].sum() / max(d.sum(), 1e-12))
            scores.append([part, part / max(mask.mean(), 1e-12)])
        rows[k] = dict(
            scores=scores,
            distance=float(dist[d.argmax()] / 16) if d.sum() > 0 else None,
            total=float(d.sum()),
            mean_l2=float(l.mean()),
            peak=int(d.argmax()),
        )
    return rows


def perturb(m, r, w, idx):
    intervals = r["word_intervals"]
    j = max(range(r["first"], r["last"] + 1), key=lambda i: intervals[i][1] - intervals[i][0])
    s, e = intervals[j]
    clip = min(len(w), max(e + 15360, 30720))
    w = w[:clip]
    size = min(1600, e - s)
    rng = np.random.default_rng(20261214 + idx)
    cuts = {"target": (s + e - size) // 2}
    others = [(a, b) for i, (a, b) in enumerate(intervals) if i != j and b - a >= size and b <= clip]
    if others:
        a, b = min(others, key=lambda ab: abs(ab[0] - s))
        cuts["other"] = (a + b - size) // 2
    gaps = [
        (a, b)
        for a, b in zip([0] + [x[1] for x in intervals], [x[0] for x in intervals] + [len(w)])
        if b <= clip and b - a >= size
    ]
    if gaps:
        a, b = max(gaps, key=lambda ab: ab[1] - ab[0])
        cuts["silence"] = (a + b - size) // 2
    taper = np.ones(size, dtype="float32")
    taper[:160] = np.linspace(0, 1, 160)
    taper[-160:] = taper[:160][::-1]
    base, _, mel = capture(m, w)
    observations = []
    for role, start in cuts.items():
        x = w[start : start + size]
        noise = rng.normal(size=size).astype("float32")
        noise *= np.linalg.norm(x) / np.linalg.norm(noise)
        for op, y in [("attenuate", x * 0.05), ("noise", noise), ("sham", x)]:
            if op == "sham" and role != "target":
                continue
            variant = w.copy()
            variant[start : start + size] = x + taper * (y - x)
            for norm in ["standard", "fixed"]:
                alt, _, f = capture(m, variant, w if norm == "fixed" else None)
                outside = (np.arange(mel.shape[1]) * 160 < start - 320) | (
                    np.arange(mel.shape[1]) * 160 > start + size + 320
                )
                observations.append(
                    dict(
                        op=op,
                        norm=norm,
                        role=role,
                        start=start,
                        end=start + size,
                        mel_outside=float(np.abs(f[:, outside] - mel[:, outside]).mean()),
                        mel_floor=float(f.max() - 2.0),
                        response=response(base, alt, start, start + size),
                        target=response(base, alt, cuts["target"], cuts["target"] + size),
                    )
                )
    return observations


def variant(w, r):
    s = r["word_intervals"][r["first"]][0]
    e = r["word_intervals"][r["last"]][1]
    direction = r["sign"]
    # Transfer a slice of the adjacent pause across the entire phrase.
    # Identical speech, same number of samples. Only edit inside the pause boundaries.
    a = max(0, s - 320)
    b = min(len(w), e + 320)
    anchor = (15360 - (e - s) - 3200) // 2 + (3200 if direction < 0 else 0)
    origin = s - anchor
    n = 15360
    raw = np.pad(w, (max(0, -origin), max(0, origin + n - len(w))))[max(0, origin) : max(0, origin) + n]
    assert len(raw) == n
    l, h = a - origin, b - origin
    waves = [raw]
    for frames in [5, 10]:
        delta = frames * 320
        if direction > 0:
            assert h + delta <= n and e + r["after"] >= b + delta
            v = np.concatenate((raw[:l], raw[h : h + delta], raw[l:h], raw[h + delta :]))
        else:
            assert l >= delta and s - r["before"] <= a - delta
            v = np.concatenate((raw[: l - delta], raw[l:h], raw[l - delta : l], raw[h:]))
        assert len(v) == n and np.array_equal(
            v[anchor + direction * delta : anchor + direction * delta + e - s], w[s:e]
        )
        waves.append(v)
    waves.append(np.pad(raw, (0, 2560)))
    return origin, anchor, e - s, waves


def drift(m, w, t):
    origin = max(0, t - 240000 - 15360)
    base = capture(m, w[origin:t])[0]
    rows = []
    for ms in [160, 320, 640, 960]:
        end = t + ms * 16
        for mode, start in [("fixed", origin), ("rolling", max(0, t - 35 * 320 - 240000))]:
            after = capture(m, w[start:end])[0]
            for k, v in base.items():
                first = (t - start) // 320
                d, l = metrics(v[-35:], after[k][first - 35 : first])
                rows.append(dict(ms=ms, mode=mode, origin=start, layer=k, d=d.tolist(), l2=l.tolist()))
    return rows


@torch.inference_mode()
def main(run, out, rank, world):
    m = load_model(rank)
    state = m.init_streaming_state("zh")
    prompt = m._streaming_user_audio_prompt_embeds("zh", is_final_turn=False)[0]
    col = state.system_cache_len + prompt.shape[1]
    if rank == 0:
        save(out / "drift.json", drift(m, pcm(read(run / "panel.jsonl")[9]), 16 * 15360))
    for idx, r in enumerate(read(run / "stimuli.jsonl")):
        if idx % world != rank:
            continue
        w = pcm(r)
        origin, anchor, duration, waves = variant(w, r)
        ids = m.tokenizer.encode(r["zh"], add_special_tokens=False)
        assert m.tokenizer.decode(ids) == r["zh"]
        shifts = []
        for j, wave in enumerate(waves):
            states, emb, _ = capture(m, wave)
            cols = list(range(col, col + emb.shape[1]))
            rows, _ = forced(m, state, emb, ids, False, cols)
            np.save(
                out / f"move{idx}_{j}.npy", torch.stack((rows[:, :-1].mean(1), rows[:, 1:].mean(1))).numpy()
            )
            if j == 0:
                base = states
            if j in (1, 2):
                delta = r["sign"] * j * 5
                mask = (np.arange(48) * 320 >= anchor) & (np.arange(48) * 320 < anchor + duration)
                x = np.flatnonzero(mask)
                shifts.append(
                    {
                        k: dict(
                            stay=float(metrics(z[x], states[k][x])[0].mean()),
                            shift=float(metrics(z[x], states[k][x + delta])[0].mean()),
                        )
                        for k, z in base.items()
                    }
                )
        save(
            out / f"meta{idx}.json",
            dict(
                origin=origin,
                anchor=anchor,
                duration=duration,
                ids=ids,
                shifts=shifts,
                perturb=perturb(m, r, w, idx),
            ),
        )
        print("OK", idx, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]), *map(int, sys.argv[3:5]))

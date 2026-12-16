"""One-device correctness and resource gate for a frozen training manifest."""
import hashlib
import math
import json
from pathlib import Path
import sys
import time

sys.modules.setdefault("bitsandbytes", None)
import torch
from torch.nn import functional as F

from stage01.retain_schedule import schedule
from stage01.retain_sft import RetainLoRA, audio_digest, build_tree, encode_turns, reference_logits, tree_logits
from stage01.train_sft_v2 import PROTOCOL, SEED, _audio, _read_rows, _touched_groups, set_local_device
from proposed_modules.backbone_simulsense import WhisperQwenSTModel


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def host_cosine(x, y):
    products, aa, bb = [], [], []
    for a, b in zip(x.split(262144), y.split(262144), strict=True):
        a, b = a.double(), b.double()
        products.append(float(a @ b))
        aa.append(float(a @ a))
        bb.append(float(b @ b))
    value = math.fsum(products) / math.sqrt(math.fsum(aa) * math.fsum(bb))
    if not -1.000000000001 <= value <= 1.000000000001:
        raise ValueError("Invalid cosine")
    return value


def main(root, out):
    orig = root.parent / "en_zh_960ms_sft_short_window_20261213_r1"
    rows = _read_rows(orig / "train.jsonl", 8000)
    mapping = {x["id"]: x for x in map(json.loads, (root / "mapping.jsonl").open())}
    home = Path.cwd().parents[1]
    device = set_local_device(0)
    torch.manual_seed(SEED)
    model = WhisperQwenSTModel.from_simulsense_dir(
        **PROTOCOL, device=device, whisper_path=str(home / "models/whisper-large-v3"),
        qwen_path=str(home / "models/Qwen3-8B"),
        simulsense_dir=str(Path.cwd() / "assets/models/SimulSense/translation/en-zh"))
    net = RetainLoRA(model, rank=16, joint_adapter=True)
    assert model.dtype == torch.bfloat16 and model.llm.config._attn_implementation == "sdpa"
    groups = {"speech_adapter": [], "lora": []}
    frozen = {}
    for name, p in net.named_parameters():
        if p.requires_grad:
            groups["lora" if ".lora_" in name else "speech_adapter"].append((name, p))
        else:
            frozen[name] = p._version
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-5, fused=False, foreach=False)

    def prepare(row, holds):
        wav, turns = _audio(row, model)
        assert audio_digest(wav) == mapping[row["id"]]["pcm_sha256"]
        plan = schedule([e for e, ids in turns], lambda end, size, i: holds[i])
        return encode_turns(model, wav, turns, row["natural_end"], plan)

    short = next(r for r in rows if r["natural_end"] and len(r["turns"]) == 4 and
                 r["turns"][-1]["end_sample"] % 15360 and any(not t["target_text"] for t in r["turns"]))
    system, parts = prepare(short, [35, 0, 15])
    tree = build_tree(system, parts)
    a, b, c = tree.branches[0]
    hashes = [digest(parts[0].speech[:, :-35]), digest(tree.inputs[:, a-13:a])]
    assert hashes[0] == hashes[1]
    hidden = []
    hook = model.llm.get_base_model().model.layers[0].register_forward_hook(
        lambda mod, args, output: hidden.append(output))
    with torch.autograd.profiler.profile(use_device=None, use_cpu=True) as profile:
        logits = tree_logits(model, tree)
    hook.remove()
    ops = sorted({x.key for x in profile.key_averages() if any(
        s in x.key.lower() for s in ("attention", "softmax", "bmm", "flash"))})
    print("OPERATORS", ops, "SHARED", hashes)
    n = len(parts[-1].labels)
    g, h = torch.autograd.grad(F.cross_entropy(logits[-n:].float(), tree.labels[-n:]),
                               (hidden[0], parts[0].speech), retain_graph=True)
    norms = [float(x.detach().cpu().float().norm()) for x in (g[:, b:c], h[:, :-35], g[:, a:b], h[:, -35:])]
    print("CROSS_TURN", norms)
    assert min(norms[:2]) > 0 and norms[2:] == [0, 0]
    with torch.no_grad():
        saved = tree.inputs
        tree.inputs = saved.clone()
        tree.inputs[:, a:b] = torch.randn_like(tree.inputs[:, a:b])
        changed = tree_logits(model, tree)
        tree.inputs = saved
        j = len(parts[0].labels)
        assert not torch.equal(changed[:j].cpu(), logits[:j].cpu())
        assert digest(changed[j:]) == digest(logits[j:])
    loss = F.cross_entropy(logits.float(), tree.labels)
    loss.backward(retain_graph=True)
    grads = {name: p.grad.detach().cpu().float() for members in groups.values() for name, p in members}
    opt.zero_grad(set_to_none=True)
    model.llm.get_base_model().model.recompute_retain_layers = False
    ref = reference_logits(model, system, parts)
    ref_loss = F.cross_entropy(ref.float(), tree.labels)
    ref_loss.backward()
    model.llm.get_base_model().model.recompute_retain_layers = True
    cos = {}
    for k, members in groups.items():
        x = torch.cat([grads[name].flatten() for name, p in members])
        y = torch.cat([p.grad.detach().cpu().float().flatten() for name, p in members])
        cos[k] = host_cosine(x, y)
    diff = float((logits.detach().cpu().float() - ref.detach().cpu().float()).abs().max())
    flips = int((logits.detach().cpu().argmax(1) != ref.detach().cpu().argmax(1)).sum())
    stats = dict(ops=ops, hashes=hashes, norms=norms, max_error=diff, flips=flips, labels=len(tree.labels),
                 ce=float(loss.detach()), reference_ce=float(ref_loss.detach()), cosine=cos)
    print("BF16", stats)
    assert ops and diff <= .5 and abs(stats["ce"] - stats["reference_ce"]) <= .05 and min(cos.values()) >= .98
    opt.zero_grad(set_to_none=True)
    hidden.clear()
    del logits, ref, loss, ref_loss, tree, system, parts, saved, grads, profile
    before = {name: p.detach().cpu().clone() for group in groups.values() for name, p in group}
    stats["steps"] = []
    long = max(rows, key=lambda r: (len(r["turns"]), len(r["target_text"])))
    for row, holds in [(short, [35, 0, 15]), (long, [35] * 30)]:
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.monotonic()
        system, parts = prepare(row, holds)
        tree = build_tree(system, parts)
        z = tree_logits(model, tree)
        loss = F.cross_entropy(z.float(), tree.labels)
        loss.backward()
        check = _touched_groups(groups, None)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.npu.synchronize()
        seconds = time.monotonic() - start
        extra = sum(t.close.shape[1] for t in parts if t.retain)
        carry = sum(t.retain for t in parts)
        length = tree.inputs.shape[1]
        stat = dict(turns=len(parts), mask=list(tree.mask.shape), length=length, original=length-extra-carry,
                    duplicate_text=extra, carry=carry, seconds=seconds, tokens_s=length/seconds,
                    peak_bytes=torch.npu.max_memory_allocated(), ce=loss.item(), gradients=check)
        if row is short:
            stat["changes"] = _touched_groups(groups, before)
        print("RESOURCE", stat)
        stats["steps"].append(stat)
        del tree, parts, z, loss
    assert all(p._version == frozen[k] and p.grad is None for k, p in net.named_parameters() if k in frozen)
    with (out / "gate.json").open("x") as f:
        json.dump(stats, f, indent=2, allow_nan=False)
    print("RETAIN_GATE_OK")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

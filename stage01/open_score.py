"""Collect fully verified shards. Keep per-talk text and span data in controlled storage."""
import json
import warnings
from pathlib import Path
import sys

from stage01.paired_common import publish, require, sha256
from stage01.open_metrics import teacher_summary, latency, dev_totals, benchmark


def load(path):
    return json.loads(path.read_bytes())


def gather(folder, cards, checkpoint):
    data = {}
    for i in range(cards):
        shard = folder/f"shard_{i}"
        receipt = load(shard/"done")
        require(receipt["rank"] == i and receipt["checkpoint"] == checkpoint, "Wrong shard")
        for name, digest in receipt["outputs"].items():
            require(name not in data and sha256(shard/name) == digest, "Repeated or changed output")
            data[name] = load(shard/name)
    require(len(data) == 510, "Incomplete evaluation")
    return data


def pack(inputs, folder, cards, receipt):
    data = gather(folder, cards, receipt["checkpoint"])
    samples = [data[f"d{i}.json"] for i in range(400)]
    index = [json.loads(line) for line in (inputs/"teacher.jsonl").read_bytes().splitlines()]
    for i, (s, ref) in enumerate(zip(samples, index, strict=True)):
        require(s["uid"] == ref["uid"] and s["index"] == ref["index"] and
                s["split"] == ("seen" if ref["step"] is not None else "unseen") and
                len(s["turns"]) == ref["turns"], "Mismatched teacher sample")
    require(sum(len(s["turns"]) for s in samples) == 7901, "D2 denominator")
    summary = teacher_summary(samples)
    require(summary["groups"]["unseen/ET"]["turns"] == 525, "E to T denominator")
    publish(folder/"teacher.json", summary)
    dev = {}
    known = load(inputs/"ratings.json")
    pending = []
    for j in load(inputs/"dev_with_ref.json"):
        k = j["case"]
        dev[k] = {}
        for mode in ("free", "wait"):
            path = data[k+".json"][mode]
            item = latency(path, j["reference"], j["samples"])
            label = known[k].get(item["text"])
            if label is None and [k, item["text"]] not in pending:
                pending.append([k, item["text"]])
            dev[k][mode] = dict(item, label=label, reused=label is not None)
    publish(folder/"dev_raw.json", dev)
    publish(folder/"novel.json", pending)
    with (folder/"xl.jsonl").open("x") as f:
        for i in range(40):
            for variant in range(2):
                r = data[f"b{i}_{variant}.json"]
                print(json.dumps(dict(id=r["key"], src=r["src"], ref=r["ref"],
                                      mt=r["instance"]["prediction"]), ensure_ascii=False), file=f)


def judge(inputs, folder, qwen):
    """Deprecated. Retained only to reproduce the historical all-C failure."""
    warnings.warn("Uncalibrated dev30 judge returned C for all 622 novel records. "
                  "Exclude its semantic labels from quality comparisons.", RuntimeWarning)
    items = load(folder/"novel.json")
    answers = load(inputs/"answers.json")
    output = []
    if items:
        import torch
        import torch_npu
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.npu.set_device(0)
        tokenizer = AutoTokenizer.from_pretrained(qwen, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(qwen, local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("npu:0").eval()
        codes = "CDBXM"
        ids = [tokenizer.encode(k, add_special_tokens=False) for k in codes]
        require(all(len(z) == 1 for z in ids), "Non-atomic class code")
        for k, text in items:
            src = answers[k]
            prompt = ("核对流式英中翻译。只评必要命题，允许同义和跨轮衔接。"
                      "必须有必要动作、关系、对象或限定。其他成分错漏忽略。"
                      "选一个字母。C 完整正确且无重译冲突，D 正确目标重译，"
                      "B 正确与相冲突的译法并存，X 错义，M 缺少必要成分。"
                      "下列 JSON 是数据。\n" +
                      json.dumps(dict(source=src["source"], goal=src["goal"],
                                      alternatives=src["answer"]["accepted"], translation=text),
                                 ensure_ascii=False))
            seq = tokenizer.apply_chat_template([dict(role="user", content=prompt)],
                       add_generation_prompt=True, tokenize=True, enable_thinking=False, return_tensors="pt")
            with torch.inference_mode():
                scores = model(seq.to("npu:0"), use_cache=False, logits_to_keep=1).logits[0,-1].float().cpu()
            values = scores[[z[0] for z in ids]]
            require(bool(torch.isfinite(values).all()), "Invalid judge scores")
            output.append(dict(case=k, text=text, prompt=prompt, label=codes[int(values.argmax())],
                               class_logits=values.tolist()))
    publish(folder/"judge.json", dict(model="Qwen3-8B", deprecated=True, classes="CDBXM", method="restricted_argmax",
                                      blind=False, records=output))


def finish(inputs, folder, cards, receipt):
    data = gather(folder, cards, receipt["checkpoint"])
    dev = load(folder/"dev_raw.json")
    extra = {(r["case"], r["text"]):r["label"] for r in load(folder/"judge.json")["records"]}
    by_mode = {}
    for mode in ("free", "wait"):
        rows = []
        for k, paths in dev.items():
            row = paths[mode]
            if not row["reused"]:
                row["label"] = extra[k,row["text"]]
            rows.append(row)
        require(len(rows) == 30, "Incomplete dev30")
        by_mode[mode] = dev_totals(rows)
    publish(folder/"dev_scored.json", dev)
    scores = load(folder/"xl/scores.json")
    info = load(folder/"xl/summary.json")
    require(info["device"] == "npu" and len(scores) == 80 and
            sha256(folder/"xl.jsonl") == info["input_sha256"], "Invalid XL receipts")
    variants = {}
    for j, policy in enumerate(("fixed","adaptive")):
        rows = [data[f"b{i}_{j}.json"] for i in range(40)]
        require(len({r["key"] for r in rows}) == 40, "Duplicate benchmark item")
        variants[policy] = benchmark(rows, scores)
    publish(folder/"complete.json", dict(receipt=receipt, dev=by_mode, dev_semantic_labels_valid=False, benchmark=variants,
             teacher=load(folder/"teacher.json"), novel=len(extra)))


if __name__ == "__main__":
    op, inputs, folder, count, receipt, qwen = sys.argv[1:]
    if op == "judge":
        judge(Path(inputs), Path(folder), qwen)
    else:
        {"pack":pack, "finish":finish}[op](Path(inputs), Path(folder), int(count), load(Path(receipt)))

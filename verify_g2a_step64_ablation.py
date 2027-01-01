"""Recompute the public ablation tables from anonymous sufficient statistics.

No model, network or private files needed. This checks arithmetic, not semantic
ratings. Run with --tables for full JSON including all paired differences.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def ratio(x, n):
    return x / n if n else None


def difference(new, old):
    assert new.keys() == old.keys()
    return {k: None if new[k] is None or old[k] is None else new[k] - old[k] for k in old}


def parse_dev(row):
    n = row["n"]
    counts = Counter(row["labels"])
    assert set(counts) <= set("CDBXM") and sum(counts.values()) == n
    assert 0 <= row["delayed_text"] <= row["eos"] <= n
    assert 0 <= row["eos"] <= row["blank"] <= row["generated"]
    assert 0 <= row["capped"] <= row["generated"]
    assert 0 <= row["p"] <= n
    assert row["enc"] == row["commit"] + row["drain"] + row["old"]
    assert row["peak"] <= 114
    return dict(n=n, clean=counts["C"], covered=sum(counts[k] for k in "CDB"),
                duplicate=counts["D"], conflict=counts["B"], wrong=counts["X"],
                missing=counts["M"], eos=row["eos"], p_eos=row["p"]/n,
                gap=row["gap"]/n, blank=row["blank"], final_blank=row["last_blank"],
                tokens=row["tokens"], overrides=row["override"], final_overrides=row["final_override"],
                release_blank_clean=row["delayed_text"], release_blank_uncovered=row["blank_miss"],
                laal_ms=ratio(row["laal"], row["laal_n"]), laal_n=row["laal_n"],
                first_content_ms=ratio(row["lag"], row["lag_n"]), first_n=row["lag_n"],
                old=row["old"], max_old=row["peak"], encoder_frames=row["enc"],
                committed=row["commit"], drained=row["drain"], draft_frames=row["draft_frames"],
                release_frames=row["release_frames"], capped=row["capped"],
                generated=row["generated"], all_blank=row["allblank"], deferred=row["deferred"])


def binary_pair(matrix, valid):
    gain = sum(n for (a, b), n in matrix.items() if a not in valid and b in valid)
    loss = sum(n for (a, b), n in matrix.items() if a in valid and b not in valid)
    both = sum(n for (a, b), n in matrix.items() if a in valid and b in valid)
    n = gain + loss
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(gain, loss) + 1)) / (2**n))
    return dict(up=gain, down=loss, both=both, neither=sum(matrix.values())-n-both, exact_p=p)


def pairs(dev, rows):
    out = {}
    for key, data in dev["pairs"].items():
        before, after = key.split(">")
        x, y = rows[before], rows[after]
        assert x["n"] == y["n"] == sum(data["labels"].values()) == sum(data["eos"].values())
        d = difference(y, x)
        for pos, name in enumerate((before, after)):
            counts = Counter()
            for label, n in data["labels"].items():
                counts[label[pos]] += n
            assert counts == Counter(dev["totals"][name]["labels"])
        checks = {}
        for field, valid in (("clean", "C"), ("covered", "CDB"), ("eos", "1")):
            tab = binary_pair(data["eos" if field == "eos" else "labels"], valid)
            assert tab["both"] + tab["down"] == x[field]
            assert tab["both"] + tab["up"] == y[field]
            assert tab["up"] - tab["down"] == d[field]
            checks[field] = tab
        out[key] = dict(delta=d, **checks)
    return out


def parse_teacher(data):
    n, body, tokens, p, gap, first, first_text, ce, empty, end, macro = data
    assert 0 <= body <= n and 0 <= empty <= n and 0 <= p <= n and tokens >= body
    assert first >= first_text - 1.e-6 and ce >= first_text - 1.e-6
    assert (not body and not tokens) or tokens
    return dict(n=n, body=body, tokens=tokens, p_eos=ratio(p, n), gap=ratio(gap, n),
                first_ce=ratio(first, n), first_body_ce=ratio(first_text, body),
                body_ce=ratio(ce, tokens), eos_top1=ratio(empty, n),
                end_ce=ratio(end, n), macro_ce=ratio(macro, body))


def teacher_tables(raw):
    rows = {k: {a: parse_teacher(v) for a, v in g.items()} for k, g in raw.items()}
    labels = ("base", "fixed0", "fixed18")
    comparisons = [(a+"@0", a+"@18") for a in labels]
    comparisons += [(a+"@"+q, b+"@"+q) for q in ("0", "18") for a, b in
                    (("base", "fixed0"), ("base", "fixed18"), ("fixed0", "fixed18"))]
    differences = {}
    for k, group in rows.items():
        assert len({(r["n"], r["body"], r["tokens"]) for r in group.values()}) == 1
        differences[k] = {x+">"+y: difference(group[y], group[x]) for x, y in comparisons}
    for split in ("seen", "unseen"):
        def bucket(group):
            return raw[split+"/"+group]
        for a in bucket("all"):
            assert bucket("initial")[a][0] == bucket("final")[a][0] == 200
            for full, parts in (("all", ("initial", "all_TT", "all_TE", "all_EE", "all_ET")),
                                ("internal", ("TT", "TE", "EE", "ET")),
                                ("internal", ("streak0", "streak1", "streak2", "streak3")),
                                ("final", ("natural_final", "crop_final")),
                                ("internal_T", ("internal_cross", "internal_new", "internal_punct"))):
                for i, total in enumerate(bucket(full)[a]):
                    val = sum(bucket(part)[a][i] for part in parts)
                    assert math.isclose(val, total, rel_tol=1.e-8, abs_tol=1.e-7), (split, a, full, i)
            assert bucket("old_tail")[a][0] == 0
    assert sum(rows[s+"/all"]["base@0"]["n"] for s in ("seen", "unseen")) == 7901
    return rows, differences


def compute(data):
    dev = data["dev"]
    rows = {k: parse_dev(v) for k, v in dev["totals"].items()}
    contrasts = pairs(dev, rows)
    strata = {k: parse_dev(v) for k, v in dev["by_position"].items()}
    for arm in ("base", "fixed0", "fixed18"):
        for mode in ("free", "wait"):
            r = rows[arm+"/"+mode]
            assert r["n"] == 30 and r["old"] == 3654
            assert r["clean"] == data["prior_clean"][arm][mode]
        for mode in ("joined", "defer_once", "wait_cap3"):
            assert rows[arm+"/"+mode]["release_frames"] == sum(int(k)*n for k,n in data["release"].items())
    for arm, n in (("fixed0", 5), ("fixed18", 7)):
        assert rows[arm+"/rank2"]["n"] == rows[arm+"/wait_subset"]["eos"] == n
        assert rows[arm+"/R0_free"]["old"] == rows[arm+"/R0_wait"]["old"] == 0
        for mode in ("free", "wait", "R0_free", "R0_wait"):
            subset = [v for k, v in dev["by_position"].items() if k.startswith(arm+"/"+mode+"/")]
            for key in ("n", "p", "gap", "eos"):
                assert math.isclose(sum(s[key] for s in subset), dev["totals"][arm+"/"+mode][key])
    d2, changes = teacher_tables(data["teacher"])
    trans = data["transitions"]
    rates = {}
    for scope in ("all", "nonfinal"):
        for z in ("0", "1", "2", "3", "E", "T"):
            key = scope+"_"+z
            rates[key] = trans[key+"_e"]/trans[key+"_n"]
        rates[scope+"_2plus"] = (trans[scope+"_2_e"]+trans[scope+"_3_e"])/(trans[scope+"_2_n"]+trans[scope+"_3_n"])
    return additional(data, dict(dev=rows, pairs=contrasts, by_position=strata, teacher=d2,
                teacher_differences=changes, transition_rates=rates))


def additional(data, result):
    controls = {}
    for key, raw in data["controls"].items():
        n = raw["n"]
        assert n == (7 if key.endswith("/k0") else 200)
        assert 0 <= raw["eos_flips"] <= raw["top_flips"] <= n
        assert abs(raw["sum"]) <= raw["abs_sum"] + 1e-9
        controls[key] = dict(n=n, mean=raw["sum"]/n, mean_abs=raw["abs_sum"]/n,
                             rms=math.sqrt(raw["squared_sum"]/n), max_abs=raw["max_abs"],
                             top_flips=raw["top_flips"], eos_flips=raw["eos_flips"])
    result["decomposition"] = {}
    for key, group in data["decomposition"].items():
        result["decomposition"][key] = {}
        for name, (n, flips, loss, action, prob) in group.items():
            ref = data["teacher"][key][name]
            assert n == ref[1] and math.isclose(loss, ref[6])
            assert 0 <= action <= loss + 1.e-5 and 0 <= flips <= n
            assert 0 <= prob <= n
            result["decomposition"][key][name] = dict(n=n, stopped=flips, first_ce=loss/n,
                action=action/n, conditional=(loss-action)/n, p_eos=prob/n)
    result["controls"] = controls
    result["narrow"] = data["narrow"]
    assert sum(data["release"].values()) == 30
    assert len(result["dev"]) == 33
    assert sum(x["n"] for k,x in result["dev"].items() if not k.endswith("_subset")) == 882
    assert sum(x["capped"] for x in result["dev"].values()) == 0
    assert data["metadata"]["reviewed"] + data["metadata"]["reused"] == 410
    result["metadata"] = data["metadata"]
    result["release"] = data["release"]
    result["contrasts"] = {}
    for mode in ("free", "wait"):
        for where in ("all", "k0", "internal", "final"):
            rows = result["dev"] if where == "all" else result["by_position"]
            suffix = "" if where == "all" else "/"+where
            a, b, c, d = [rows.get(arm+"/"+route+mode+suffix) for arm in ("fixed0","fixed18")
                          for route in ("R0_", "")]
            if a is None:
                assert b is c is d is None
                continue
            assert a["n"] == b["n"] == c["n"] == d["n"]
            result["contrasts"][mode+"/"+where] = dict(
                n=a["n"], at0=difference(c,a), at18=difference(d,b), change0=difference(b,a),
                change18=difference(d,c), interaction=difference(difference(d,c),difference(b,a)))
    for arm, stats in data["narrow"].items():
        assert stats["literal_rank2"] == stats["rank2_or_tie"] == stats["n"]
        assert stats["n"] == result["dev"][arm+"/rank2"]["n"]
        assert stats["below_half"] <= stats["below_six"] <= stats["n"]
        assert math.isclose(stats["p_sum"], data["dev"]["totals"][arm+"/wait_subset"]["p"],abs_tol=0.001)
    for name, diag in data["actions"].items():
        row = result["dev"][name]
        assert diag["changed_stop"] == row["overrides"]
        assert diag.get("debt_changed", 0) == row["final_overrides"]
        assert diag["natural_eos"] == row["overrides"] + row["blank"]
    result["sensitivity"] = data["sensitivity"]
    result["actions"] = data["actions"]
    for name, (full, restricted) in data["sensitivity"].items():
        assert full == result["dev"][name]["clean"] and 0 <= full-restricted <= 3
    result["d1_dispersion"] = {}
    for name, group in data["d1"].items():
        report = result["contrasts"][name.replace("initial","k0")]
        result["d1_dispersion"][name] = {}
        for key, stat in group.items():
            n = stat["n"]
            assert n == report["n"] and stat["positive"]+stat["negative"] <= n
            column = dict(A0="change0",A18="change18",R0="at0",R18="at18",interaction="interaction")[key]
            mean = stat["sum"]/n
            assert math.isclose(report[column]["p_eos"],mean,abs_tol=1e-9)
            se = math.sqrt(max(0.,stat["sumsq"]-n*mean**2)/n/(n-1)) if n>1 else None
            result["d1_dispersion"][name][key] = dict(mean=mean,se=se,up=stat["positive"],down=stat["negative"])
    for split in ("seen", "unseen"):
        for key, row in result["teacher_differences"].items():
            if not key.startswith(split+"/"):
                continue
            row["interaction"] = difference(row["fixed18@0>fixed18@18"], row["fixed0@0>fixed0@18"])
    return result


def render(data):
    out = ["# 零训练诊断汇总表", "", "每组顺序为初值、A0、A18。R 是推理或教师树留帧数。"
           "概率用百分数，差值用百分点，时延用毫秒。语义每个 talk 一票。", ""]
    def table(title, header, rows):
        out.extend(["## "+title, "", "|"+header+"|", "|"+"---|"*(1+header.count("|"))])
        for row in rows:
            assert len(row)==1+header.count("|")
            out.append("|"+"|".join("—" if x is None else str(x) for x in row)+"|")
        out.append("")
    def f(x, scale=1, places=3):
        return None if x is None else f"{x*scale:.{places}f}"
    rows = data["dev"]
    pairs = data["pairs"]
    names = [k for k in rows if not k.endswith("_subset")]
    table("逐路径终态与放行轮", "权重 / 路径|题|完整|覆盖|重复|冲突|错义|漏|首停|平均停止概率 %|EOS 分差|首停后完整|末轮空|触发改写轮|末轮改写",
          [[k, r["n"], r["clean"], r["covered"], r["duplicate"], r["conflict"], r["wrong"],
            r["missing"], r["eos"], f(r["p_eos"],100,2), f(r["gap"]), r["release_blank_clean"],
            r["final_blank"], r["overrides"], r["final_overrides"]] for k in names for r in [rows[k]]])
    table("实际旧帧与时延", "权重 / 路径|自由轮|空轮|旧帧总计|单轮最大旧帧|有效切片帧|草稿帧|提交 KV 帧|末轮排空帧|LAAL|有效题|首个正文延后|有正文题|长度耗尽",
          [[k, r["generated"], r["blank"], r["old"], r["max_old"], r["encoder_frames"], r["draft_frames"],
            r["committed"], r["drained"], f(r["laal_ms"],1,1), r["laal_n"], f(r["first_content_ms"],1,1),
            r["first_n"], r["capped"]] for k in names for r in [rows[k]]])
    table("同题差值，后者减前者", "前者 → 后者|完整增 / 损|覆盖增 / 损|首停增 / 减|停止概率差|旧帧差|LAAL 差",
          [[k.replace(">"," → "), *[str(v[z]["up"])+" / "+str(v[z]["down"]) for z in ("clean","covered","eos")],
            f(v["delta"]["p_eos"],100,2), v["delta"]["old"], f(v["delta"]["laal_ms"],1,1)]
           for k,v in pairs.items()])
    table("推理 2×2 分层", "路径 / 轮次|题|A0 R0|A0 R18|A18 R0|A18 R18|R0 臂差|R18 臂差|交互",
          [[k, v["n"], *[f(data["by_position"][arm+"/"+route+k]["p_eos"],100,2)
            for arm in ("fixed0","fixed18") for route in ("R0_","")],
            *[f(v[t]["p_eos"],100,2) for t in ("at0","at18","interaction")]]
           for k,v in data["contrasts"].items() if not k.endswith("/all")])
    for split in ("seen","unseen"):
        for title, keys in (("主分桶", ("initial","TT","TE","EE","ET","final")),
                            ("补充分层", ("internal","internal_T","internal_E","natural_final","crop_final",
                                         "cross","new","old_tail","internal_cross","internal_new","internal_punct"))):
            table("教师强制 "+split+" "+title, "桶|权重@R|轮|正文 token|停止概率 %|EOS 分差|首监督 CE|首正文 CE|正文 CE",
                  [[key, name, v["n"], v["tokens"], f(v["p_eos"],100,2), f(v["gap"]), f(v["first_ce"]),
                    f(v["first_body_ce"]), f(v["body_ce"])] for key in keys
                   for name,v in data["teacher"][split+"/"+key].items()])
    table("R18 减 R0 的同输入首轮负对照", "权重 / 样本|题|平均停止概率差|绝对差均值|最大绝对差|首选不同|EOS 决策不同",
          [[k,v["n"],f(v["mean"],100,3),f(v["mean_abs"],100,3),f(v["max_abs"],100,3),v["top_flips"],v["eos_flips"]]
           for k,v in data["controls"].items()])
    table("强制第二候选", "权重|题|第二名核对|低于 0.50|低于 0.60|分差小于 0.35|平均 EOS %|平均第二名 %",
          [[a, v["n"], v["literal_rank2"], v["below_half"], v["below_six"], v["under_bias"],
            f(v["p_sum"]/v["n"],100,2), f(v["best_p_sum"]/v["n"],100,2)] for a,v in data["narrow"].items()])
    table("动作规则干预", "权重 / 路径|原首停|改写|仅标点|有前空的末轮|末轮改写|保留高概率停止",
          [[name, v["natural_eos"], v["changed_stop"], v.get("punctuation_only",0), v["debt_final"],
            v.get("debt_changed",0), v["high_stop_kept"]] for name,v in data["actions"].items()])
    table("连续空轮后停止", "内部轮前连空|Control 标签 %|未访问初值 R18 %|未访问 A0 R18 %|未访问 A18 R18 %",
          [[k if k<3 else "≥3", f(data["transition_rates"]["nonfinal_"+str(k)],100,2),
            *[f(data["teacher"]["unseen/streak"+str(k)][arm+"@18"]["p_eos"],100,2)
            for arm in ("base","fixed0","fixed18")]] for k in range(4)])
    table("事后分解，未访问的有正文轮", "桶|权重@R|有正文轮|首选 EOS|平均停止概率 %|首正文 CE|开口 CE|开口后条件 CE",
          [[key,name,r["n"],r["stopped"],f(r["p_eos"],100,2),f(r["first_ce"]),f(r["action"]),f(r["conditional"])]
           for k, group in data["decomposition"].items() if k.startswith("unseen/")
           for key in [k.split("/")[1]] for name,r in group.items() if not name.startswith("base")])
    return "\n".join(out).rstrip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", action="store_true")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name("G2_A_STEP64_ABLATION.json").read_text())
    result = compute(data)
    if args.markdown:
        print(render(result))
    elif args.tables:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        assert Path(__file__).with_name("G2_A_ABLATION_TABLES.md").read_text() == render(result) + "\n"
        print("Verified ablation totals, paired transitions, latency and teacher strata.")

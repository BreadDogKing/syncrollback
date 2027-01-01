"""Render only aggregate development results. Raw trajectories stay local."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
names = dict(natural="自然",hard="困难",zero="零",c2="C2",fixed="Fixed@C2",mfa="MFA",fixed_mfa="Fixed@MFA")
metrics = json.loads((root/"metrics.json").read_text())
paired = json.loads((root/"paired.json").read_text())


def report():
    for g,arms in metrics.items():
        for a,x in arms.items():
            yield names[g]+" · "+names[a],x


def details():
    for g,h in paired.items():
        for k in ("strict","all"):
            yield names[g]+("严格" if k=="strict" else "全词内"),h[k]


def frac(value):
    return "/".join(map(str,value)) if value[-1] else "—"


def diff(t):
    return f"{t['delta']*100:+.2f}" if t["n"] else "—"


def interval(t):
    return ("["+", ".join(f"{v*100:+.2f}" for v in t["ci"])+"]") if t.get("ci") else "—"


def cells(t):
    return "|".join(str(t[k]) for k in ("n","both","win","loss","neither","unknown"))+"|"+diff(t)


with (root/"TABLES.md").open("x") as file:
    def emit(text=""):
        print(text,file=file)
    emit("""# 四臂与附加对照实测表

## 实收与物理覆盖

覆盖按切点计，三数依次为完整、部分、零。总帧包含末轮接收。均值按所有非末轮决策，毫秒为旧音频长度。左窗是 Whisper 附加上下文总秒数，不计入旧帧。末轮右界取整分列提前、相等、延后。所有已解码臂均核对左右界和有效帧。

|组与策略|切点|总帧|末轮收帧|帧/切点|ms/切点|左窗 s|严格|全词内|末轮取整|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for label,s in report():
        counts = ["/".join(str(s["coverage"][k].get(c,0)) for c in ("full","partial","none")) for k in ("strict","all")]
        rounded = "/".join(str(sum(n for e,n in s["rounding"].items() if (int(e)>0)-(int(e)<0)==sign)) for sign in (-1,0,1))
        emit(f"|{label}|{s['cuts']}|{s['total']}|{s['final']}|{s['average']:.3f}|{s['ms']:.2f}|{s['left_samples']/16000:.2f}|{counts[0]}|{counts[1]}|{rounded}|")
    emit("""
## 整句质量与延迟

每行 30 句。XL 为 XCOMET-XL 原始句分均值。长度比按非空白字符，RTF 为耗时与音频时长比。延迟、平均发射、轮耗时 P95 和最大排队均以 ms 计。平均发射与 LAAL 分开计算。空译不计入句均延迟。计时含在线策略计算，为单次实测。

|组与策略|BLEU|chrF|XL|长度比|空译|触顶轮|CU-LAAL|CA-LAAL|平均发射 CU/CA|RTF|P95|最大排队|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for label,s in report():
        emit(f"|{label}|{s['bleu']:.2f}|{s['chrf']:.2f}|{s['xl']:.5f}|{s['ratio']:.3f}|{s['empty']}|{s['cap']}|{s['cu_laal']:.0f}|{s['ca_laal']:.0f}|{s['cu_emit']:.0f}/{s['ca_emit']:.0f}|{s['rtf']:.3f}|{s['p95']:.0f}|{s['peak_ms']:.0f}|")
    emit("""
## 立即 EOS 与静音

EOS 为首步直接停笔次数/该层轮数。最后两列 EOS 区分新增短尾和整块末轮。静音列为误留次数/该层全部切点、浪费帧、占本臂全部重听帧的百分比。近词界含 60 ms。固定对照没有静音检测，列出其同口径留尾代价。

|组与策略|≤48|49–60|61–83|短尾末轮|整块末轮|静音全部|近词界|深静音|精确词界|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for label,s in report():
        vals = [frac(v) for v in s["eos"].values()]
        for k in ("silence","near","deep","boundary"):
            v=s["negative"][k]
            share = f"{v['share']*100:.2f}%" if v["share"] is not None else "—"
            vals.append(f"{v['held']}/{v['n']} · {v['frames']} · {share}")
        emit("|"+label+"|"+"|".join(vals)+"|")
    emit("""
## 语义结果

单次策略隐藏的 AI 审读，待独立复核。每行先列本臂判定，再列所有臂共同可判定集合。晚补指首次正确晚于观察轮。首错包括后续补正的错误，抢错为不晚于首切轮的首错。遗漏不包含已判错译。双译仅计目标词。

|组与策略|可判|未知|按时|句末|晚补|遗漏|首错|抢错|双译|冲突|共同可判|共同按时|共同句末|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for label,v in details():
        for a,x in v["arms"].items():
            vals = [x[k] for k in ("n","unknown","timely","final","late","missed","wrong","early_wrong","double","conflict")]
            vals.extend(v["common"][a][k] for k in ("n","timely","final"))
            emit("|"+label+" · "+names[a]+"|"+"|".join(map(str,vals))+"|")
    emit("""
## C2 对 Fixed@C2 按源词配对

差为仅 C2 对减仅 Fixed 对，再除以共同可判数，单位为百分点。区间按 talk 配对重采样。附加行的胜负方向为 MFA 对 Fixed@MFA。

|组与时点|可判|均对|仅前者|仅后者|均未对|未知|差|有效场|95% 区间|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|""")
    for label,s in details():
        for k,v in (("timely","按时"),("final","句末"),("mfa_pair","MFA 按时")):
            if k in s:
                t=s[k]
                emit(f"|{label} · {v}|{cells(t)}|{t['talks']}|{interval(t)}|")
    emit("""
## 覆盖、需求与词端

前四个维度均用严格目标，词端行用额外敏感性目标。按时和句末均以同一对策略的共同可判项计算。首切后收到的实际区间决定覆盖状态。固定配额为该切点实收帧数。整词短组包括 400 ms。

|组别与分层|可判|按时均对|仅 C2|仅 Fixed|均未对|未知|按时差|句末仅 C2|句末仅 Fixed|句末差|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    desc = dict(coverage=["均完整","C2 新增完整","C2 损失完整","均未完整"],required=["需 ≤8 帧","需 9–35 帧","需 >35 帧"],
                duration=["整词 ≤400 ms","整词 >400 ms"],quota=["配额足够","配额不足"],edge=["严格","近词首","近词尾","两端重叠"])
    for g,s in paired.items():
        for k,groups in s["strata"].items():
            for v,(kind,j) in zip(desc[k],groups.items(),strict=True):
                if kind=="strict":
                    continue
                t=j["final"]
                emit(f"|{names[g]} · {v}|{cells(j['timely'])}|{t['win']}|{t['loss']}|{diff(t)}|")
    emit("""
## 每场按时胜负

每格按共同可判数、仅 C2 对、仅 Fixed 对排列。按本轮样本首次出现的顺序匿名编号，不公布原始语料标识。只列有严格共同可判项的场次。

|场次|自然|困难|
|---:|---:|---:|""")
    cols = [list(v["strict"]["timely"]["by_talk"].values()) for v in paired.values()]
    for i in range(max(map(len,cols))):
        emit(f"|{i+1}|"+"|".join("/".join(map(str,col[i])) if i<len(col) else "—" for col in cols)+"|")

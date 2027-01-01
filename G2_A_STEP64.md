# G2-A 在第 64 步触发双臂止损

2026-12-29，En→Zh。授权后以 `0caa3e5d433007a5908bc16f7945919b9d325abe` 正式启动，目标为两遍共 500 步。第一个监测点的决定为 **STOP**。A18 相对共同初值新增 6 题终态错漏，同时修复 2 题，净增 4 题，达到[预注册止损线](PREREGISTRATION.md#训练中途止损)。没有第 65 步、500 步比较或 En→De 结果。

## 同题比较

共同初值复用锁定的 step 0。两臂各训练 64 步，每步 32 条，分别固定保留 0 和 18 帧。对两份实载检查点统一用 R18、960 ms、贪心、不做外部截断，单卡顺序推理，各 21 条、186 轮。语义分母为预先核准的 18 题，另 3 题继续记未知。

- 终态错漏为初值 6 题、A0 7 题、A18 10 题。A0 相对初值新增 3 题、修复 2 题。A18 相对 A0 新增 3 题、修复 0 题。只有 A18 对初值触线。
- 提前无据承诺由初值 11 题降至两臂各 2 题，无法抵消错漏。仅在末轮首次完整正确的题数依次为 0、1、0。锚点两轮空停依次为 0、1、1。
- 机械检查覆盖全部 21 题。三组均无整段空输出或长度耗尽。有正文也可能漏掉必要成分。

逐题判断由 Codex 执行者非盲完成，已见源文、ASR、锁定命题、初值判断、臂身份和逐轮提交。未人工听音，未经独立复判。按累计提交检查全部必要成分和矛盾，允许等义。时间与事件仅并列而未表达限定关系、列出可能结果而省去必要频率限定，均按漏义计。两类边界判断各涉及 A18 一题。若其中任一题改判正确，A18 对初值净增将降为 3 题。本次按锁定判据执行 STOP。建议核对这两类必要成分的判读一致性。小样本监测无法确定退化原因或给出整体翻译质量结论。

## 现场与复核

VC 双节点 Ascend 910B3，各 8 卡、160 CPU、960 GiB。核评另用 1 卡、20 CPU、120 GiB。训练作业北京时间 09:16:54 至 10:34:15，终态 Terminated。核评作业 10:09:32 至 10:27:50，终态 Completed。第 1、2 步梯度及更新审计通过。外部发布 STOP 后，A0 拒绝继续并写入 ABORT，A18 读到联停信号。16 份进程退出收据均为退出码 1，0 份放行确认。未续跑或重交。

受控复核覆盖 16 份账本，每臂 2,048 次访问。调用 `reconcile_order` 对账顺序、PCM、配额、学习率和冻结状态，以 `snapshot`、`score` 和 `check_turns` 复查检查点、前后指纹和轨迹。原文、判断原件、权重与调度日志保留在受控环境。[公开摘要](G2_A_STEP64.json)提供配对计数和证据散列，允许复算阈值，逐题语义复核仍需受控证据。未重跑既有探针和初值，未使用封存集。

在训练版本及其兼容 CPU 环境下，将摘要路径作为参数复算止损项。

```bash
python3 -B - G2_A_STEP64.json <<'PY'
import json, sys
from stage01.paired_safety import stop_reasons
with open(sys.argv[1]) as f:
    data = json.load(f)
t = data["totals"]
for pair, counts in data["paired_wrong"].items():
    new, old = pair.split("-")
    assert sum(counts.values()) == data["semantic_n"]
    assert counts["new_wrong"] + counts["both_wrong"] == t[new]["wrong"]
    assert counts["resolved"] + counts["both_wrong"] == t[old]["wrong"]
reasons = stop_reasons(t["base"], t["fixed0"], t["fixed18"])
assert reasons == data["reasons"] == ["A18-base/wrong"]
print(data["decision"], reasons)
PY
```

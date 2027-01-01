# 44bcff2 复审补正 · 零更新

**维持 HOLD。** 本轮没有重跑原 dev32 自由生成或八卡训练，没有新优化器更新、候选入库或封存集访问。新真机前向仅用于 A0 等价和既有 step_1 的长音频重载诊断。CPU 回归里的小模型合成测试不计为研究训练。英中开发工程结果不外推至英德。可机器核对的散列、逐监督位误差与提交帧数见 [收据](PREFLIGHT_RECEIPTS.json)。

## 证据入口

|补正|处理及边界|
|---|---|
|G5|[原录音、旧窗、原包及听审记录](SOURCE_RECONCILIATION.md)。归档窗口一致，T22 的个体听觉冲突未获独立裁定。各自保留原始记录与未知状态。新 1a 包与 1b 判定物理隔离。|
|G1|[15 条匿名逐例依据](HOLD_DIAGNOSIS.md)。用旧 932 行做离线重算，不重跑生成。每个原始选择与 EOS 概率必须精确匹配。|
|G3|[上轮八卡记录](HOLD_ENGINEERING.md) 保留。本轮增加 rank 顺序强校验、后程连空恢复和前两步分组日志。尚无真实第 2 步更新。|
|G2|[预注册 v1](PREREGISTRATION.md)。A0 与 A18 仅在同一训练图中改变固定留尾。已锁内部留出，尚无足量未曝光材料支撑决策级比较。|

## G1 验收方法

输入文件、旧探针及 step500 元数据的固定散列列在收据。新设备入口另外核对基座、特征提取器、分词器及适配器文件，联合权重加载沿用分文件校验。旧收据只需 CPU 复算。构造 30 个有效题 × 2 条文本历史的 466 个原路线键，各再有一个切换留尾的探针。逐步用已接受 ID 的首 token 检验选择，空 ID 时必须命中实际停止 ID 151645。即使记录声称匹配，也要由原始数据重新验证。重复、漏行、非期望键、选择或概率漂移均抛错，不能打印完成标志。切换路线只要求覆盖完整，不要求和原路线首选相同。本轮 466/466 匹配，最大绝对概率差为 0。

持有原始收据者可在仓库根目录执行以下只读核验。变量分别指向开发清单、原配对裁决、两份短窗旧轨迹和旧探针结果。

```bash
python3 -B - "$DEV" "$SCORES" "$OLD0" "$OLD18" "$PROBES" <<'PY'
from pathlib import Path
import sys
from stage01.release_receipts import verify_archive
print(verify_archive(dict(zip(("dev","scores","old0","old18"), sys.argv[1:5])), Path(sys.argv[5])))
PY
```

## G3 顺序及梯度

- 旧 8 × 4 账本按原 Control 与 SEED 的采样器重算。每个 rank 的第 i 个微批次必须命中全局第一批中 i×8+rank 的样本，i 从 0 起，epoch 必须为零。实测 32/32 一致。第三微批本地梯度 8 种，第四微批归约后 1 种，更新参数 1 种。新增互换两个 ID 仍有 32 个互异值的拒绝测试。
- 逐张量比较历史 step_0 与 step_1 导出的 safetensors，LoRA A 初始全零 0/252，变化 0/252；B 初始全零 252/252，变化 252/252；adapter 变化 4/4。首步 B 为零使 A 的链式梯度可为零。首步 6e−7 × 0.01 = 6e−9，低于 FP32 epsilon，权重衰减可能无可见差异。旧收据只有组合梯度，不能从参数未变反推出每个梯度值。
- 正式固定计划每一步检查每个可训练张量的梯度是否存在且有限，不要求非零或必变。第 1、2 步按 adapter、lora_A、lora_B 记录非零数、真实变化数、零梯度和可观测变化缺失的分类，区分“与零 B 初值相容”和“有梯度但没有可观测更新”。后者需查舍入、优化器状态等，未断言原因。整组连续两步为零或未变打印复核警报，按预注册执行人工暂停。重算计数 hook 在循环外的 finally 释放，异常也清理。第 2 步仅以合成张量验证诊断逻辑，无真实第 2 步数据。

## G2-A 输入与零更新对照

固定计划共用 RetainLoRA、非重入层重算、损失、种子时机、8×4 采样和 500 步学习率。正式入口需提供固定的 step_0 目录，检查元数据和文件散列，并从 base_v2 在 LoRA 创建前按相同种子重建，要求四组参数散列与归档初值一致。不会把已冻结的推理模型直接当作可训练模型。相同初始化约束只用于固定计划，保留其他旧模式的学习率语义。

原始 fixed18 计划逐条重建零留尾的完整时序，重新计算所有物理边界，保留顺序及 PCM 身份。两份计划各 8,000 条，两个 epoch 的 16,000 个访问按 rank、微批次序号、epoch、ID、学习率、PCM 散列串联后 SHA-256 相同。第 1、50、500 步分别为 6e−7、3e−5、0。最后一步调度到零，即使有梯度也可能无参数变化。

复算环境为 Ascend 910B4-1 一卡、20 CPU、120 GB，torch 2.6.0、Transformers 4.57.6、PEFT 0.18.1。只运行下列两个独立进程。fixed0 用归档 step_0 验证种子重建身份，fixed18 从原 step_1 加载。两次运行均核验前后整个模型参数散列不变。

```bash
set -euo pipefail
common=(--manifest "$CONTROL" --whisper "$WHISPER" --qwen "$QWEN" --simulsense "$SIMULSENSE")
python3 -B -m stage01.paired_preflight fixed0 "${common[@]}" --plan "$PLAN0" --checkpoint "$STEP0" --output "$A0_RECEIPT"
python3 -B -m stage01.paired_preflight fixed18 "${common[@]}" --plan "$PLAN18" --checkpoint "$STEP1" --output "$LATE_RECEIPT"
```

A0 比较实际启用梯度图的树前向与普通教师强制输入，两侧语音输入、位置、监督标签逐项一致。26.88 秒人工窗 101 个位置、26.05 秒自然窗 102 个位置，合计 203/203 个监督位置上全词表 logits 最大绝对误差 0，首选翻转 0，CPU FP64 CE 两侧分别为 3.4257248285、2.9834036159。两条长样本不能证明所有数据、反向梯度或长程训练的等价性。

## G3 补测结果与精度限制

本次只重载旧八卡更新后的 step_1。按首批 32 条的原顺序，取第一条时长超过 18 秒、t17 起在滚动窗内出现至少两轮教师空停且下一轮恢复正文的样本。该人工切窗长 26.88 秒，共 28 轮，natural_end=false。旧进程没有为这条轨迹保存重载前快照，只能作本次重载内对照。step_0 的 A0 也使用相同音频，但权重、留尾策略均不同，不能用作重载前快照。

- 计划和音频按散列绑定。树路径与逐轮拼接参考共用逐轮语音编码，独立构造上下文。原文重分词并逐轮追加 151645，与 101 个监督标签完全一致。逻辑位置与提交前缀映射通过校验。全词表 logits 最大绝对差 0.4375，CPU FP64 平均 CE 依次为 3.5089677892、3.5085333395，绝对差约 0.00043445。符合预设 BF16 界限 0.5 和 0.05。
- **首选相同 97/101，不能宣称逐位等价。** 从 0 计数，位置 1（t0）树选 EOS、逐轮选正文，位置 35（t9）相反，位置 59（t16）与 87（t24）均为正文之间的翻转。前两处是轮末监督位。两种教师路径都强制使用同一历史，不能据此断定自由生成的句子一致。
- 自由流式推理独立重编码。28/28 轮的语音嵌入散列、重送帧、音频切片、提交区间与预定视图吻合。首轮提交 30 帧，随后 26 轮各 48 帧，末轮 66 帧，连续覆盖 [0,1344)。所有草稿 token 均照原样提交，外部截断关闭，人工切窗未触发自然句末提示。28 轮均以 EOS 停止，均有新增正文，最长自由连空为 0。未覆盖自由生成下空停后的自行恢复。

|轮|编码起点样点|监督下标区间|教师目标|最大绝对差|树 / 逐轮平均 CE|首选翻转|
|---|---:|---|---|---:|---|---:|
|t18|30720|[66,67)|仅 EOS|0.15625|6.363969 / 6.337152|0|
|t19|46080|[67,68)|仅 EOS|0.125|3.000478 / 3.001632|0|
|t20|61440|[68,77)|8 个正文 token 和 EOS|0.25|1.319463 / 1.320552|0|

单卡任务已完成。设备使用提交任务时冻结的代码，paired_preflight、两种教师计算、音频读取、计划加载、样本选择和指纹核验路径与本提交相同。随后增加的计划导出、旧八卡账本拒绝逻辑、正式训练梯度记录及调度入口在 CPU 核验。没有在设备上执行新训练循环。

## 公开摘要复核

以下命令仅检查公开摘要的算术、身份绑定及预注册文件完整性。复算原始声音、生成、梯度和逐位置 logits 需要受控材料。公开包不含这些原件。

```bash
python3 -B - <<'PY'
import hashlib, json
from pathlib import Path
r = json.loads(Path("PREFLIGHT_RECEIPTS.json").read_text())
assert hashlib.sha256(Path("PREREGISTRATION.md").read_bytes()).hexdigest() == r["prereg_sha"]
g = r["g1"]["check"]
assert g["cases"] == 30 and g["original"] == g["switched"] == g["choice_match"] == 466
assert g["max_stop_error"] == 0
d = r["old_ddp"]
assert d["ordered_id_matches"] == d["ranks"] * d["accumulation"] == 32
s = r["reserve"]
assert s["A_safety"] + s["B_locked"] == s["reserve_talks"] == 69
assert s["AB_overlap"] == s["train_overlap"] == s["dev_overlap"] == 0
for mode, data in r["device"].items():
    assert data["updates"] == 0 and data["manifest"] == s["hashes"]["control.jsonl"]
    assert data["plan"] == s["hashes"][mode + ".jsonl"]
    for c in data["controls"]:
        assert c["labels_equal"] and c["positions"] == len(c["positional_max_abs"])
        assert c["max_abs"] == max(c["positional_max_abs"]) <= .5
        assert abs(c["ce"][0] - c["ce"][1]) <= .05
        assert c["flips"] == len(c["flip_details"])
        if mode == "fixed0":
            assert c["hashes"][0] == c["hashes"][1] and c["max_abs"] == c["flips"] == 0
        else:
            assert c["blank_run"] == [18, 19] and c["recovery"] == 20
            assert all(c["origin"][i] > 0 for i in [18, 19, 20])
            assert sum(c["submitted_frames"]) * 320 == c["samples"]
            assert c["exact_audio_and_commits"] and c["stops"]["eos"] == c["turns"] == 28
            assert c["flips"] == 4 and c["max_free_empty"] == 0
assert sum(x["positions"] for x in r["device"]["fixed0"]["controls"]) == 203
print("PUBLIC_SUMMARY_OK")
PY
```

## CPU 核验边界

目标离线 Ascend 镜像 Linux aarch64、torch 2.6.0 CPU 路径下，禁用设备自动导入和第三方 pytest 插件，按既有快照流程运行 python3 -m pytest tests/ -q，329 项通过，保留 torchvision 图像扩展警告。针对 test_causal_probe_revision.py 第 74 行，单独复算最大绝对差 5.960464477539063e−8，原 rtol=0、atol=1e−7 未修改。评审员在 macOS ARM64 上的原快照记录为相关三文件 46/46、全量 312/313，约 1.192e−7 超界。未独立复测 macOS，不能宣称跨平台全绿。两位评审均未独立重跑 NPU。

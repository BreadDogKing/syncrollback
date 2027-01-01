# G3 与 G4 工程复核方法

## 测试范围

在评审快照根目录运行以下 CPU 回归。使用小型模型、合成输入和假流式模型。Ascend 镜像内 CPU 运行时关闭设备后端自动加载、禁用第三方 pytest 插件并在导入 torch 前将 torch_npu 和 bitsandbytes 设为不可用。保持镜像自带 torch 和 CANN。

```bash
python3 -m pytest tests/test_fixed18.py tests/test_release_replay.py tests/test_stage01_pipeline_e2e.py -v
python3 -m pytest tests/ -q
```

G4 先在旧实现复现 7 个失败。按给定固定配额进行留尾时最多留 max(0, S−1)，同时遵守全局 cap。1 帧、2 帧、18 帧、19 帧的非末轮分别测试，核对下一轮实际重送和末轮归零。这里修改的是固定提交路径，独立的解码前切分策略不在变更范围。数据集入口在读取音频前要求每行显式给出布尔 natural_end，缺字段、null、整数、字符串均拒绝。旧清单须根据实际录音结尾或人工裁窗补齐字段，不允许整批默认真。原 CPU 端到端和签名清单测试用例已明确写出端点属性。

## 八卡冒烟复现

仅限已获准的独立工程检查。使用未改动的原始 Control 与 fixed18 音频计划，按生产读取器核对所有行。冻结初值配置、采样与计算图；只读取首个全局批次的音频，硬上限一个优化器更新。使用单机 8 NPU、160 CPU、960 GB，镜像内每个 rank 各绑定一张卡，新建输出目录，关闭外部网络依赖。持有受控输入的复现者用下列命令。禁止替换成 train 模式。

```bash
set -euo pipefail
args=(--whisper-path "$WHISPER" --qwen-path "$QWEN" --simulsense-dir "$SIMULSENSE"
      --manifest "$ORIGINAL_CONTROL" --retain-plan "$ORIGINAL_FIXED18"
      --retain-plan-mode fixed18 --output-dir "$FRESH_OUTPUT")
torchrun --standalone --nproc-per-node=8 --module stage01.train_sft_v2 ddp_smoke18 "${args[@]}"
ASCEND_RT_VISIBLE_DEVICES=0 python3 -B -m stage01.train_sft_v2 ddp_reload18 "${args[@]}"
```

每个 rank 记录 4 次微批次的同步开关、首层进入次数、学习率、梯度与更新摘要。检查非重入 checkpoint 反向重算，末个微批后 HCCL 同步，裁剪前记录全量可训练梯度散列，裁剪上限 1。保存 step_1 后先在 rank 0 获取重载前收据，训练进程退出后独立加载，要求逐项精确相等。比较四组权重及打包教师 logits 的字节散列、教师标签和位置、语音嵌入散列、提交帧段、逐轮提示、自由生成 token 与文本、停止原因。未测试断点恢复优化器、长程数值稳定性或质量收益。

## 受控诊断回放

```bash
python3 -B -m stage01.diagnose_fixed18_release \
  --dev "$FROZEN_DEV" --scores "$LOCKED_SCORES" --old0 "$AUDIT_R0" --old18 "$AUDIT_R18" \
  --whisper "$WHISPER" --qwen "$QWEN" --simulsense "$SIMULSENSE" \
  --checkpoint "$SHORT_WINDOW_STEP500" --output "$FRESH_PROBE"
```

回放用单卡、20 CPU、120 GB。输入须为冻结的逐轮 ID 和原始切窗，依原始摘要校验。每条轨迹按旧提交重建，切换策略时仍强制同一文本。公开入口用显式路径替代受控作业的路径和散列常量。核心 first 和 probe 函数与实机代码一致。运行后须逐轮确认 choice_match 及 p_error，失败不得据此作归因。受控核验脚本另查波形、旧音频重送、各阶段分母和汇总。中间轮切换提示属于局部诊断，禁止将其用作运行时规则或将探针输出写入后轮。

## 本轮实测收据

英中单机 Ascend 910B3，PyTorch 2.6.0、Transformers 4.57.6、PEFT 0.18.1，BF16 SDPA，960 ms，固定 R18，15 秒 Whisper 左上下文。调度终态 Completed，用时 11 分 28 秒。原始 Control 和固定计划仅用于入口一致性及首批工程检查。没有训练候选、更新后评测或保存后续步。

|检查|实测|
|---|---|
|全局批次|8 个 rank × 4 个微批，32 条互异轨迹，661 轮，2,629 个含 EOS 监督位置|
|同步顺序|八个 rank 均为 false、false、false、true；每个微批首个解码层被调用 2 次|
|HCCL|第 3 个微批后梯度散列有 8 种，第 4 个微批同步后 1 种；更新参数散列 1 种|
|学习率与数值|第 1 步为 3e−5 / 50 = 6e−7；32 个损失范围 2.365010 至 7.396726；裁剪前总范数 3.956704|
|参数组|speech_adapter 与 LoRA 的最大参数梯度 L2 分别 1.772224、1.524042，更新 4/4、252/504；冻结参数无梯度或版本变化|
|长录音|32 条中 22 条超过 18 秒，其中 6 条在 t17 及之后仍有连续至少两轮空目标|
|重载样本 1|26.05 秒自然结尾，28 轮，102 个监督位置，8 个空目标，最长从 t0 起连续 3 轮。t17–t27 的 encoder_start_sample 为 15,360 至 168,960，步长 15,360|
|重载样本 2|9.60 秒人工切窗，10 轮，42 个监督位置，2 个非连续空目标，末轮未发自然句末提示|
|重载结论|两份快照逐项相等且文件字节相同。38 轮均以 EOS 结束，没有 48 token 耗尽。两条录音的自由生成均未出现空轮，连续空停覆盖来自真实教师分配|

LoRA 首步允许部分因子零梯度。此处使用正式 warmup，不能与旧单卡常数学习率下的更新张量数直接比较。重载验证在新进程复用相同输入，不是独立性能评测。

|对象|SHA-256|
|---|---|
|冻结 Control|3f75fd520aa730e54876458ae65cd9a46ed7af79cdf35c4747af7dc352045af0|
|fixed18|1901dbc6d43c6faa84031b6e3989f203e2b573d3af2bea035cc9c0f37b84694a|
|同步梯度|e0a42b4c359bada2f18f81d49faab8b51c90c4b1a34e2e6eb1741cdd33809ac7|
|更新参数|a5e889e3fcbf14fa2e81707a057c4822f3683296e1afe1db0ffb82036f6e0ec0|
|step_1 元数据|be593fbaf69d072930b04b993fb07795bb354408e961211db472f0a173227310|
|重载前与重载后快照|70d670576ad5f9359ada6605838b273b133c63f127c0fba340f97848d4278727|

公开快照 CPU 回归 313 项通过，受控目录 fixed18 与跨阶段冒烟 44 项通过。两者均有 torchvision 图像扩展警告。初次完整回归发现一条旧合成签名清单未写明端点，补全合成输入后通过。以上均未读取封存集。

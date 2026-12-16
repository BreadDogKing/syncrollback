# AlignAtt 诊断复现说明

随评审提供采集器、干预和离线分析代码及汇总。所有逐样本输入、分叉盲表与权重留在受控工作区。代码按本批编号读取，单条按半开区间计，0 起算。用其他数据重做时需修改样本数、长句索引、置信标定与预算点。请在新实验目录复现，避免覆盖已有记录。

## 环境与观测

基于三线门禁评审快照 3064b2a。使用仓库的 910B 环境、冻结的短窗 step500、C2 和旧线性头。保持 Transformers 4.57.6、PEFT 0.18.1、BF16 和 SDPA，单例无补齐，不裁剪 KV。仓库根目录可先运行下列无需真实语料的回归测试。

```bash
python3 -m pytest tests/test_proposed_modules.py tests/test_stage01_pipeline_e2e.py tests/test_whisper_streaming_acoustics.py -v
```

真实实验脚本依赖受控输入。每个任务分别保存代码、输入校验和、运行配置与输出。设置 PYTHONPATH 包含仓库根目录，并从根目录启动。下面以每个任务仅用一张卡为例。多卡时令 rank 取 0 到 world−1，每个进程使用一张不同的卡，按全局清单序号分片。分片前锁定全部配额。

```bash
set -euo pipefail
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
run=runs/en_zh_960ms_alignatt_20261214_r1
mkdir -p "$run/collect_r1/npu_run" "$run/move_r1/npu_run"
python3 "$run/collect.py" "$run" "$run/collect_r1/npu_run" 0 1
python3 "$run/move.py" "$run" "$run/move_r1/npu_run" 0 1
```

- `panel.jsonl` 含 40 条真实语音，第 10 条为长句。每条含 id、wav_path、offset_sec、samples、pcm_sha256、labels、word_intervals 和非末轮 cuts。PCM 散列取单声道 16 kHz 小端有符号 16 位波形区间。观察器的输入仅为截止当前轮的波形及已有状态。
- `stimuli.jsonl` 含 32 个停顿足够的短语，另需 first、last（含末词）、before、after、sign 和 zh。幅度为 5 和 10 帧，固定该短语的译文作为教师强制目标。另加 8 帧静音检测按末尾偏置。
- `turnsN.json` 保留累计接受历史、token 前缀文本、KV 区间与时间映射。第 0 到 9 条运行双轨迹和显式概率检查。语音概率数组仅保存所需查询行的语音列，形状为 1152 × (正文长度+1) × 可见语音键数。最后一行是最后正文的 readback，空轮只有一个停笔行。长句不保留大数组。
- `anchors.jsonl` 中 idx 和 turn 关联观测，token 为半开范围，intervals 为原词区间并集，talk 为分组键，status 取 current、history 或 partial。`tail_labels.jsonl` 包含 idx、turn、talk、key、raw（未裁剪帧数，无法判断为 null）、empty 和 category。只用已见源前缀与真实提交标签确定未译起点。两种标签均应在检查策略结果前锁定。

## 定位与覆盖

```bash
python3 "$run/score.py"
python3 "$run/crossfit.py"
python3 "$run/frontier.py"
python3 "$run/paired_coverage.py"
```

score 生成两种查询行的全头表与候选集合。crossfit 独立地将每个评估折的 talk 同时从自然语音和移词排序中排除。frontier 读取 readback K8 的未平滑分布，在相同轨迹上计算实际可用 token 行、Q85、置信筛选、联合建议量和声学基线。paired_coverage 只比较事后匹配的计划量。8 个固定前缀对照的词句属于受控材料，单独生成后可运行 `python3 "$run/frontier.py" control`。

## 固定历史配对

`cases.jsonl` 含 50 个切点，分别标记 idx、turn、focus、observe、plans。focus 为源词编号集合，observe 为第一个可观测且该词已完整可见的轮次。plans 中 zero 为 0，mfa 在切中词内时回到词首，oracle 与 frozen 同取 min(35, raw)，fixed 取相邻累计配额之差。第 i 个配额为 floor((i+1)T/N) − floor(iT/N)，T 为语义参照总帧数，N 为分叉数。

```bash
mkdir -p "$run/branch_r1/npu_run"
python3 "$run/branch.py" "$run" "$run/branch_r1/npu_run" 0 1
```

每个切点保存分叉前 KV 长度、各臂计划与实收、旧向量和新帧散列及后续独立解码。核对 R 为零的路径与原轨迹等价。盲评时合并完全相同的后续译文，随机隐去策略名，标记目标首次正确表达的轮次。对无法判断的目标，全部策略成对排除语义分数，保留预算。按原始 talk 配对、固定配额，取 2,000 次有放回样本的 2.5% 与 97.5% 分位，种子 20261214。

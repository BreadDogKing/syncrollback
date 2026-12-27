# 自适应声学回看

Stage 1 CLI 在新的声学实验中默认使用冻结的 C2 和 `balanced`。混合门控的树权重为 0.50，触发阈值为 0.50，漏词头代价为 80。每轮新增 960 ms，最多保留连续 35 帧。每帧为 320 个 16 kHz 样点。

## 主线与实验分支

本版本从 [PR 16](https://github.com/BreadDogKing/syncrollback/pull/16) 单独移植声学部分。推理树、参数和特征顺序保持一致。主线支持原四个对照及三种独立 C2 策略。语义协调、MFA、G2-A 训练和止损仍由各自的实验分支管理。本次合入不改变已锁定的 0/18 帧对照或 R18 监测。

## 声学模块优化路线

以完整覆盖至少 80%、检出起点平均绝对误差不超过 5 帧为开发目标。漏检计入全部严格正例分母。以下为同一英中开发缓存的回放对比，误触发的 706 个负例含 254 个近词端切点。历史对照关闭了 Ch1 后缀扩展。

|方案|完整覆盖 / 1,566|检出起点 MAE（帧）|误触发 / 706|平均计划帧|
|---|---:|---:|---:|---:|
|历史 Ch1/Ch0|1,105|2.05|142|7.10|
|上一版固定 ExtraTrees 修正|1,318|4.63|138|10.10|
|保留旧门控、只换定位器|1,310|3.38|142|8.98|
|新门控与定位器 balanced|1,328|3.39|130|9.16|
|低误触发消融 low_fp|1,291|3.32|101|8.81|

新方案在冻结 C2 后对最近 40 个有效帧评分，直接选择 1 至 35 帧的回看长度。旧 Ch1 末帧概率参与混合打分，不作预筛。后续声学实验默认用 balanced，另保留旧规则和 low_fp 用于对照。相对历史规则，覆盖增加 223 题，平均计划多 2.06 帧，检出起点 MAE 增加 1.34 帧。不同方案的检出子集有差异。

下一步在获准的在线实验中按非末轮实际重送给 LLM 的旧帧数匹配固定基线，再分别评估英中、英德的译文质量和延迟。继续记录静音、词界和近词端的误触发，区分开发集选参与独立验证。

## 运行

已有受控权重时可显式指定路径。C2 和两个 joblib 文件按 [推理代码](proposed_modules/adaptive_acoustic.py) 中的散列检查。只加载可信来源。缺失、混用或散列不符直接报错。权重、原始回放缓存和数据清单不在公开仓库。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -B -m stage01.run_stage1_streaming \
    --manifest-jsonl "$MANIFEST" --output-dir "$OUT" --tgt-lang zh \
    --whisper-path "$WHISPER" --qwen-path "$QWEN" --simulsense-dir "$SIMULSENSE" \
    --policy probe_only --probe-ckpt "$C2" --acoustic-mode balanced \
    --acoustic-model-dir "$TREES" --chunk-ms 960 --max-retain-frames 35 \
    --whisper-left-context-ms 15000 --whisper-do-normalize --explicit-end-of-speech
```

- `scripts/03_run_stage1_compare.sh` 通过 `PROBE_CKPT`、`ACOUSTIC_MODEL_DIR`、`ACOUSTIC_MODE` 和 `ACOUSTIC_PYTHON` 支持显式配置。主线四臂脚本共用 960 ms 块长、15 秒左上下文、Whisper 归一化及文本截断的声学边界。固定留帧与重复输入仍按固定预算，零留帧始终为 0。单独运行固定对照时需显式指定匹配的声学模式以共享截断边界。选择旧协议复现用 `ACOUSTIC_MODE=legacy`。新实验使用独立 OUT_ROOT。新树与其他训练的 probe.pt 不能混用。
- 直接调用 Python 时在每个进程构建一次 `AcousticDetector(Path(folder), "balanced")`，向 `run_stage1_dataset` 或 `stream_single_utterance` 同时传入 `acoustic_detector`、冻结的 `probe` 和 `chunk_ms=960`。底层函数省略检测器时保留旧调用语义。CLI 负责校验 C2 文件。
- 原四臂的旧消融显式选择 `--acoustic-mode legacy`，保留原门控及默认 1,000 ms 的块长。自适应模式另有 `low_fp`、`lower_error`、`coverage` 三个预设。

## 受控权重与环境

原始树使用 NumPy 2.2.6、scikit-learn 1.7.2 和 joblib 1.5.3。原 Ascend 镜像里的 NumPy 1.26.0 缺少 numpy._core。单独升至 1.26.4 仍无法恢复训练期随机数生成器。可在原训练环境导出不含训练随机数状态的推理副本，保留所有拟合树。目标目录必须是新目录。

```bash
python3 -B -m scripts.export_acoustic_inference "$ORIGINAL_TREES" "$TREES"
```

在已有 SciPy 1.15.3 的 Ascend 镜像中，使用单独的依赖目录，保留镜像预装 Torch、torch_npu 和 CANN。以下是部署示例，测试使用已校验的 NumPy wheel 和现有 scikit-learn 等包副本。

```bash
python3 -m pip install --only-binary=:all: --no-deps --target "$ACOUSTIC_PYTHON" \
    numpy==1.26.4 scikit-learn==1.7.2 joblib==1.5.3 threadpoolctl==3.6.0
export PYTHONPATH="$ACOUSTIC_PYTHON${PYTHONPATH:+:$PYTHONPATH}"
```

## 策略与验收

- `probe_only`、`pre_decode_c2`、`repeated_input_c2` 直接使用新回看量，分别保留原草稿、裁切、重复输入语义。新门控独立于旧 Ch1 判断。末轮接收上轮保留帧并排空，包括裁剪末轮。
- 停顿处理、边界吸附和注意力判断可以改变最终回看量。`selective_retain` 向协调器提供新的半词判断和长度，保留原吸附和高置信度释放逻辑。
- 逐轮分别检查 `cut_in_unfinished_word`（旧 C2）、`adaptive_active`、`adaptive_requested_frames`、`a_frames`、`R_frames` 及下一轮 `actual_resubmitted_old_frames`。跨分片拒绝混合模式、参数或权重。评估预算时按下一轮实际输入核算。

En→Zh 复用自然开发集，按样本 ID 和切点样点匹配。4 个预设各 2,272 个切点与原计划差异均为 0。balanced 完整覆盖 1,328/1,566，检出正例 1,377 个，检出起点 MAE 3.39 帧，宽口径误触发 130/706。开发集参与选参。

PR 16 的 CPU 回放进一步用真实 C2、缓存 Whisper 特征和模拟草稿与提交验证 probe_only。首切点 23 帧，2,272 个切点无差异，模拟接收共 20,821 帧，含末轮 4,033 帧。两个 10 ms 零带入末轮仅核对时钟。宿主原模型回放约 36.9 秒，镜像内推理副本约 33.5 秒，包含缓存读取。没有真实 LLM 预算、在线 NPU、英德或翻译质量与延迟收益结论。

## 主线复验

在固定 Ascend 镜像的 CPU 环境复用相同的英中缓存，使用主线候选代码重新运行 probe_only。按键核对 2,272 个非末切点，差异 0，首轮请求 23 帧。逐条检查本轮实收与上一轮最终留帧，模拟接收共 20,821 帧，含末轮 4,033 帧。两条 10 ms 零带入末轮仅核对时钟。使用模拟解码，尚无在线翻译收益结论。另用小型 Qwen3 和合成音频检查奇数带入、半帧尾部及裁剪末轮。

公开包不含私有实验台账。缺失时，历史 SFT 评测单元测试使用独立的合成记录，并验证散列漂移会被拒绝。生产评测入口不使用该测试夹具。

# 自适应声学回看

Stage 1 CLI 在新的声学实验中默认使用冻结的 C2 和 `balanced`。混合门控的树权重为 0.50，触发阈值为 0.50，漏词头代价为 80。每轮新增 960 ms，最多保留连续 35 帧。每帧为 320 个 16 kHz 样点。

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

- `scripts/03_run_stage1_compare.sh` 通过 `PROBE_CKPT`、`ACOUSTIC_MODEL_DIR`、`ACOUSTIC_MODE` 和 `ACOUSTIC_PYTHON` 支持显式配置。各臂使用同一块长。选择旧协议复现用 `ACOUSTIC_MODE=legacy`。新实验使用独立 OUT_ROOT。新树与其他训练的 probe.pt 不能混用。
- 直接调用 Python 时在每个进程构建一次 `AcousticDetector(Path(folder), "balanced")`，向 `run_stage1_dataset` 或 `stream_single_utterance` 同时传入 `acoustic_detector`、冻结的 `probe` 和 `chunk_ms=960`。底层函数省略检测器时保留旧调用语义。CLI 负责校验 C2 文件。
- 旧消融显式选择 `--acoustic-mode legacy`。另有 `low_fp`、`lower_error`、`coverage` 三个预设。不要用 `--probe-trigger` 修改新门控。冻结的 D_dev、固定配额、MFA、无回看及纯语义对照保持原定义。G2-A 固定 0/18 与 R18 安全监测不改动。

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
- 语义协调保留原始 Ch0 候选、Ch1 序列和活动度。停顿处理和语义判断可以改变最终回看量。`selective_retain` 向协调器提供新的半词判断和长度，保留原吸附和高置信度释放逻辑。
- 逐轮分别检查 `cut_in_unfinished_word`（旧 C2）、`adaptive_active`、`adaptive_requested_frames`、`a_frames`、`R_frames` 及下一轮 `actual_resubmitted_old_frames`。跨分片拒绝混合模式、参数或权重。评估预算时按下一轮实际输入核算。
- 新的非末轮若最终提交零个目标 token，默认将完整未提交音频暂存到下一轮输入前部，期间不写入音频 KV 或空轮对话标记。连续空轮按原时间顺序累积。末轮接收并编码暂存音频后排空。固定协议和已有冻结配额保留原行为，可在独立实验中显式选用 `--defer-empty`，并在记录中包含暂存与实际重送帧数。连续空轮可能超过模型上下文容量，需监控错误且不得静默裁掉音频。

En→Zh 复用自然开发集，按样本 ID 和切点样点匹配。4 个预设各 2,272 个切点与原计划差异均为 0。balanced 完整覆盖 1,328/1,566，检出正例 1,377 个，检出起点 MAE 3.39 帧，宽口径误触发 130/706。开发集参与选参。

CPU 进一步用真实 C2、缓存 Whisper 特征和模拟草稿与提交验证 probe_only。首切点 23 帧，2,272 个切点无差异，模拟接收共 20,821 帧，含末轮 4,033 帧。两个 10 ms 零带入末轮仅核对时钟。宿主原模型回放约 36.9 秒，镜像内推理副本约 33.5 秒，包含缓存读取。没有真实 LLM 预算、在线 NPU、英德或翻译质量与延迟收益结论。

## Empty-turn recovery in new runs

After two non-final turns without accepted alphanumeric text, new deferred runs use C2 on recent visible speech. A retry is eligible with at least eight active frames in the last 96 visible frames. If greedy decoding would stop immediately and its stop probability is at most 0.95, inspect at most 16 highest-scoring candidates and select the first ordinary non-space token with probability at least 0.01. If none qualifies, preserve EOS. Later EOS, the normal text safety controller and truncation rules remain in effect. This is a retry threshold, not a hard output deadline: inactive audio, high stop confidence or no valid token candidate can still lead to further waiting. A successful retry does not guarantee semantic correctness.

Fixed runs use C2 only as an activity detector for this guard. Their ordinary quotas remain fixed, while an empty turn can still defer its full pending audio. Frozen protocols keep their prior behavior. The compare script enables two-turn recovery for new non-legacy comparisons and disables both recovery and deferral in legacy mode. Settings and intervention receipts are recorded per turn.

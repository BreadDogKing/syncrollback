# SyncRollback 评审资料包

**2026-12-31 全量 VC 结果与离线校验包**　[CO250/CO500 双测试集整场 37 场矩阵、Dev 2×2、K6 预算/正交/校准、EOS R2 与 BodyRecovery 开发集验证](docs/experiments/vc_results_20261231/README.md)。纯 Python 标准库一键校验：`python3 scripts/verify_public_results.py`。

**Readback 默认使用 6 头。** 常规排序文件取前六个不同位置，头号以零为起点。新的校准输出使用 `top6_heads_zh.json` 和 `top6_heads_de.json`。独立 C2 路径不启用覆盖决策。 [A18 Open-Empty 500 开发片段测试与等配额对照](docs/experiments/open_empty_20261230/K6.md)

**2026-12-30 评审入口**　[四臂训练、九臂长录音结果及未解决问题](docs/experiments/open_empty_20261230/README.md)。以原始零留尾为主基线，列出已完成评分和待评分方案。下文保留原阶段记录。

**2026-12-29 进展**　[G2-A 第 64 步止损](G2_A_STEP64.md)。A18 终态错漏相对初值净增 4 题，两臂已停止。[错漏复核](G2_A_STEP64_DIAGNOSIS.md)区分空轮、末轮补译和必要限定缺失。[30 个开发 talk 的同历史实测](G2_A_DEV30.md)补充等待与补译对照。[零训练消融](G2_A_STEP64_ABLATION.md)对照空轮历史、停止规则、留帧配额与教师强制。[Open-Empty 独立训练与里程碑评测](OPEN_EMPTY.md)沿用相同的固定数据和训练配额。下文保留此前记录。

本次集中评审从[汇总索引](REVIEW_CONSOLIDATION_20261228.md)开始。索引列出复现实验、收口问题和历史来源。

新声学实验默认使用 [冻结 C2 与自适应回看](ADAPTIVE_ACOUSTIC.md)。历史复现使用 `--acoustic-mode legacy`。

**[阶段成果与评审索引](REVIEW_GUIDE.md)** · 2026-12-14 · En→Zh 960 ms

在相同旧音频预算下，因果 Probe 比固定留尾多完整覆盖 172 个跨块词切点（392/522 对 220/522）。静音误留率 6.74% 超过 5% 上限，独立翻译诊断也未显示稳定的按时补译收益。建议暂缓 `pilot_200`，保持 `confirm50` 封存。

[三线汇总](runs/en_zh_960ms_3track_20261214_r1/REPORT.md) · [因果 Probe 结果](runs/en_zh_960ms_3track_20261214_r1/PROBE_TABLES.md) · [MFA 三臂](runs/en_zh_960ms_3track_20261214_r1/MFA_REPORT.md) · [同卡计时](runs/en_zh_960ms_3track_20261214_r1/ABBA.md) · [AlignAtt 诊断](runs/en_zh_960ms_alignatt_20261214_r1/REPORT.md)

下面四项是方法设计和代码覆盖的反例，不是正式数据集上的效果结论：

1. **真实等待双指标（消除对话 `EOS` `99.8%` 基准率假象）**：在记录 `GenerationStopReason` 排除长度上限截断的同时，显式分离 `immediate_eos_wait`（零词空等）与 `pre_tail_safe_eos`（无外部截断介入时模型草稿主动避开末尾半词危险区并停笔）。
2. **三通道探针 + `>=600ms` 长停顿分句冲刷（保护句界韵律与连续时间轴）**：通道 0（词首候选峰）与通道 1（切点词内未完指示）正交解耦，完美通过 `400ms` 词首 + `440ms` 切点反例；遇 `>=600ms` 句间长静音自动触发 `clause_pause_flushed` 结清分句，拒绝挖空静音硬拼破坏韵律。
3. **实际重递交帧数对账 + 防空轮透支保护**：`FixedBudgetHoldbackController` 精确结转 `[3, 50]` 短块差额（`[2, 10] = 12`），同时对空轮整块保留设置信用透支地板，避免人为饿死固定留尾基线后续 7 秒正常语音的留尾额度。
4. **非对称符号 `EOS` 归因（兼顾同义词采样正梯度与错词后止损保护）**：好停笔（$A_k^{\text{bnd}} > 0$）无条件奖励 `EOS`（不依赖罕见的逐 token 完全重合前缀），坏抢猜（$A_k^{\text{bnd}} \le 0$）只重罚越界短语 `"利息"` 而对紧随其后的止损 `EOS` 赋 `0.0`。

```bash
uv run --offline --with torch --with transformers --with pytest --with soundfile pytest tests/ -v
```

---

## 服务器一键运行指南（Ascend 910B，Stage 0 + Stage 1）

下列命令用于准备 **`En→Zh`** 与 **`En→De`** 的 Stage 0 + Stage 1 四路对照：`no_retain`、`repeated_input`、`fixed_holdback`、`selective_retain`。正式比较前须通过增量复读门禁并用定稿 prompt 重新标定 Top-6，见[方案与选头计划](SYNCROLLBACK_NEXT_STEPS_AND_DESIGN_RATIONALE_20261210.md)。部分补充实验脚本依赖原集群，需提供自己的模型、数据、路径和调度配置。

```bash
# 0. 检查 910B torch_npu、安装轻量依赖并跑单测和 E2E 冒烟
bash scripts/00_setup_env_910b.sh

# 1. 下载 Whisper-large-v3 + Qwen3-8B + tan-ht/SimulSense (en-zh, en-de)
#    如在内网或需镜像，可前置 HF_ENDPOINT=https://hf-mirror.com
bash scripts/01_download_stage01_assets.sh

# 2. 准备词对齐 JSONL 清单放入 assets/manifests/：
#    - probe_train.jsonl: {"wav_path": "...", "words": [{"word": "...", "start": 0.1, "end": 0.4}, ...]}
#    - calib_en_zh.jsonl / calib_en_de.jsonl: {"wav_path": "...", "target_text": "...", "words": [...]}
#    - test_en_zh.jsonl / test_en_de.jsonl: {"id": "...", "wav_path": "...", "source_text": "...", "target_text": "...", "words": [...]}

# 3. Stage 0：并行训练 0.65M 三通道探针 (NPU 0) + 标定 En->Zh / En->De Top-6 对齐头 (NPU 1/2)
bash scripts/02_run_stage0_probe_and_heads.sh

# 4. 门禁通过后再执行 Stage 1：四路使用同语向的探针、对齐头和外部截断规则。
#    repeated_input / fixed_holdback 以同语向 selective_retain 的实际重递交量为目标，
#    运行后仍需核对实际预算，再解释 OmniSTEval + XCOMET 对比结果。
# 新实验需另备冻结 C2 及推理树。旧协议使用 Stage 0 新训练的探针。
PROBE_CKPT="$C2" ACOUSTIC_MODEL_DIR="$TREES" bash scripts/03_run_stage1_compare.sh
# 复现原四臂实验可显式选择 ACOUSTIC_MODE=legacy
```

### 核心新增目录与文件
- `proposed_modules/device_compat.py`：自包含 Ascend 910B (`torch_npu` / `HCCL` / `SDPA` / `bf16`) 兼容层
- `proposed_modules/qwen3_raw_kv_fastdoa.py`：原生 `SDPA` 下的 Qwen3 Raw-KV + `FastDOAObserver` 旋转 Q/K 钩子（零 `eager` 回退）
- `proposed_modules/backbone_simulsense.py`：纯 PyTorch/HF/PEFT 的 `Whisper-large-v3 + 2-MLP + Qwen3-8B LoRA` 流式底座（单次 Whisper 编码复用于探针，零泄露草稿/提交分离 + 非对称 Raw-KV 裁剪）
- `stage01/train_probe.py` & `stage01/calibrate_heads.py`：Stage 0 探针训练与 Top-6 头标定 CLI
- `stage01/run_stage1_streaming.py` & `stage01/evaluate_stage1.py`：Stage 1 四路流式推理、LLM 输入端实际旧帧预算目标匹配、XCOMET 边界错译跨度归因与长停顿未译词审计
- `third_party/OmniSTEval/`：内置完整 `OmniSTEval` 评测包（离线可直接 `pip install --no-deps -e`）
- `tests/test_stage01_pipeline_e2e.py`：基于真实 HuggingFace `Qwen3ForCausalLM (SDPA)` 的 Stage 0 → Stage 1 全链路集成冒烟测试

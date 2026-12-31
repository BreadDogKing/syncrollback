# 2026-12-30 ~ 2026-12-31 全量 VC 集群实验结果与离线校验包

本目录收录自 PR #22 提交 `43d5b2c6fabf9e4f68c962489f8c23f54939571b` 之后、于 2026-12-30 下午至 2026-12-31 凌晨全部正常完结的 **7 组 VC 集群实验**的结构化结果、逐场（per-talk）与逐片（per-clip）明细表、配对统计检验、原始产物 SHA-256 收据与脱敏参考复现脚本。所有数据均为紧凑文本（合计 `< 1 MB`），无需连接集群或安装第三方依赖，仅凭 Python 3 标准库即可离线独立复算全部均值、空译扣分、参考字长加权指标与单场极值。

## 一键离线校验命令

```bash
# 校验本目录全部 7 组 VC 实验汇总、逐场/逐片明细算术一致性与 SHA-256 收据
python3 docs/experiments/vc_results_20261231/check_vc_results.py

# 一并校验全部公开结果包（2026-12-30 基线 + K6 + 2026-12-31 VC 全量结果）
python3 scripts/verify_public_results.py
```

---

## 收录的 7 组已完成 VC 实验

| 序号 | 远端实验目录名 | 实验内容 | 对应入库文件 |
|---:|---|---|---|
| 1 | `en_zh_fulltalk_addendum_20261230_r1` | `a18_closed_500_c2` 与 `a0_open_500_c2` 整场 37 场补充评测 | `fulltalk_summary.csv`, `fulltalk_per_talk.csv`, `fulltalk_comparisons.json` |
| 2 | `en_zh_fulltalk_addendum_20261230_r1_dev` | `acl60_dev` 训练×推理拓扑 2×2（`dev_co500`, `dev_oc500`, `dev_cc250`, `dev_oo250`） | `dev_2x2_summary.csv`, `dev_2x2_per_talk.csv`, `dev_2x2_comparisons.json` |
| 3 | `en_zh_k6_factor_20261230_r1` | `acl60_dev` 250 步交叉补齐（`dev_co250`, `dev_oc250`） | `dev_2x2_summary.csv`, `dev_2x2_per_talk.csv`, `dev_2x2_comparisons.json` |
| 4 | `en_zh_k6_zero_20261230_r1` | K6 留尾预算梯度（`gradebudget` + `clip/shuffle`）、增尾/截断正交消融（`gradeortho`）、Vecalign 动态重对齐校准（`calibration`） | `k6_budget_summary.json`, `k6_ortho_summary.json`, `k6_budget_ortho_per_talk.csv`, `k6_budget_ortho_per_clip.csv`, `calibration_summary.json`, `calibration_per_clip.csv` |
| 5 | `en_zh_k6_eos_repair_20261230_r2` | 双侧稳定 FP32 停止概率核验、48 流空轮概率结构拆分、12 轮在线分叉与末轮 `review` 提示证伪 | `eos_r2_complete.json`, `eos_r2_per_stream.csv`, `EOS_R2_REPAIR.md`, `eos_r2_verified_controls.json`, `eos_r2_rescored.json` |
| 6 | `en_zh_co_fulltalk_20261231_r1` | `a18_co_250_c2` 与 `a18_co_500_c2` 双测试集整场评测（`acl60_test` 5 场 + `mustc_test` 27 场）及 9 臂并表 | `fulltalk_summary.csv`, `fulltalk_per_talk.csv`, `fulltalk_comparisons.json` |
| 7 | `en_zh_dev_body_recovery_20261231_r1` | 开发集专属 `BodyRecovery(24, 0.50, 0.05, 0.50)` 验证（`acl60_dev` 5 场 + `mustc_dev` 3 场 + `clip` 40 片，严格未碰测试集） | `body_recovery_summary.json`, `body_recovery_per_talk.csv`, `body_recovery_per_clip.csv` |

其他支持文件：
- `arms_manifest.json`：全部评测检查点的脱敏配置、权重 SHA-256 绑定（`whisper`, `speech_adapter`, `merged_qwen`, `new_lora`, `sha`）与 7 组完结回执（其中 `en_zh_k6_zero_20261230_r1` 无顶层 `complete.json`，按分阶段产物 `gradebudget/final.json`、`gradeortho/final.json` 与 `calibration.json` 验讫；`en_zh_fulltalk_addendum_20261230_r1_dev` 实际完结于 `2026-12-30T11:21:16+08:00`，早于父提交 `43d5b2c` 的 `14:07:38+08:00`，因父提交尚未归档而一并收录于本包）。
- `raw_artifacts_sha256.json`：远端原始不可变 `runs/*` 产物文件（`summary.csv`, `comparisons.json`, `complete.json`, `final.json`, `calibration.json`, `pipeline.sha256`, `infer.sha256`, `xl.sha256`, `xxl.sha256`, `aligned.jsonl.manifest.json` 等）的 SHA-256 摘要清单。
- `published_sha256.json`：本目录所有已发布数据文件与脚本文档的 SHA-256 清单（由 `check_vc_results.py` 全量校验）。
- `repro_scripts/`：5 个脱敏后的参考运行/汇总脚本（`co_fulltalk_worker_shard.py`, `co_fulltalk_compare.py`, `body_recovery_worker.py`, `body_recovery_eval.py`, `eos_r2_repair.py`）。

### 证据来源分层边界

1. **公开仓库可完全离线复核的证据**：本目录全部 CSV/JSON 汇总、逐场/逐片明细、独立配对 Bootstrap 95% 区间（`raw`、`empty_zero (Z)`、`nonbody_zero_ref_weighted (W)`、`laal_ms`，固定 `np.random.default_rng(20261229)` 按场/片聚类 `10,000` 次重抽）及 `published_sha256.json` 均可通过纯 Python 3 标准库校验器 `check_vc_results.py`（有 `numpy` 时同步重算全部 Bootstrap 区间）离线复核。
2. **集群侧上游原始产物证据**：7 组 `runs/*` 原始逐句译文全文、逐组打分原始对象、音频与逐 rank 日志仅在集群侧保存，其不可变摘要登记于 `raw_artifacts_sha256.json`；本公开快照不包含这些大体积原始文件。

---

## 核心指标口径说明

- **`XL0` / `XXL0`**（`xl_empty_zero` / `xxl_empty_zero`）：严格空字符串译文组计 `0` 的未加权组均值。
- **`XXL_nb0_rw`**（`xxl_nonbody_zero_ref_weighted`，`43d5b2c` 新增主口径）：无正文译文组（空串或纯标点）分子贡献计 `0`，以全部可评分组的非空白参考字符长度加权。
- 逐场明细表（`fulltalk_per_talk.csv`, `dev_2x2_per_talk.csv`, `k6_budget_ortho_per_talk.csv`, `body_recovery_per_talk.csv`）同时提供每场的分子累加值（`xl_sum`, `xl_zero_sum`, `xxl_sum`, `xxl_zero_sum`, `xxl_nb0_rw_num`, `laal_sum`）与分母（`comet_n`, `latency_n`, `ref_chars_total`），可直接求和复算整集均值、任意子集（如剔除单场 `ted_1346` 后的 26 场 `mustc_test`）及配对 Bootstrap 95% CI（固定种子 `20261229`，`10,000` 次重采样）。

---

## 关键结果摘要

### 1. 9 臂 × 37 场全长矩阵（`fulltalk_summary.csv` / `fulltalk_per_talk.csv`）

| 数据集 | 策略臂 | BLEU | 空轮 / 总轮 | `hyp_null` / 组 | `LAAL` (ms) | `max_gap` (s) | `XXL0` | `XXL_nb0_rw` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `acl60_dev` (5) | `a18_co_250_c2` | 47.19 | 718 / 3588 | 0 / 394 | 1266.2 | 6.72 | 77.23 | 72.285 |
|  | `a18_co_500_c2` | 47.48 | 982 / 3588 | 3 / 398 | 1387.1 | 52.80 | 78.57 | 72.776 |
|  | `a18_open_500_c2` | 45.22 | 1185 / 3588 | 5 / 386 | 1565.4 | 21.12 | 78.16 | 72.468 |
|  | `a18_closed_500_c2` | 21.95 | 2132 / 3588 | 138 / 377 | 3971.4 | 404.16 | 46.56 | 43.21 |
|  | `a0_open_500_c2` | 45.44 | 1081 / 3588 | 4 / 396 | 1433.5 | 21.12 | 77.20 | 71.774 |
|  | `original_c2` | 46.41 | 853 / 3588 | 4 / 404 | 1326.4 | 24.96 | 77.47 | 72.203 |
|  | `original_r0` | 45.31 | 990 / 3588 | 3 / 395 | 1477.4 | 35.52 | 76.85 | 71.022 |
| `acl60_test` (5) | `a18_co_250_c2` | 46.81 | 746 / 3553 | 0 / 369 | 1210.4 | 11.52 | 77.04 | 71.11 |
|  | `a18_co_500_c2` | 47.79 | 962 / 3553 | 0 / 363 | 1381.4 | 57.60 | 78.22 | 72.15 |
|  | `a18_open_500_c2` | 46.94 | 1188 / 3553 | 0 / 363 | 1552.8 | 14.40 | 79.70 | 73.54 |
|  | `a18_closed_500_c2` | 41.10 | 1435 / 3553 | 10 / 340 | 1777.4 | 41.28 | 74.26 | 65.33 |
|  | `a0_open_500_c2` | 46.38 | 1016 / 3553 | 2 / 364 | 1316.3 | 15.36 | 77.39 | 71.03 |
|  | `original_c2` | 46.37 | 904 / 3553 | 3 / 365 | 1306.0 | 33.60 | 76.12 | 69.59 |
|  | `original_r0` | 45.74 | 996 / 3553 | 2 / 365 | 1348.8 | 31.68 | 77.35 | 71.41 |
| `mustc_test` (27) | `a18_co_250_c2` | 23.72 | 4521 / 18428 | 22 / 2465 | 1087.7 | 151.98 | 75.68 | 71.00 |
|  | `a18_co_500_c2` | 22.58 | 6409 / 18428 | 214 / 2523 | 1243.6 | 1059.00 | 70.46 | 66.50 |
|  | `a18_open_500_c2` | 22.82 | 6818 / 18428 | 64 / 2418 | 1408.7 | 181.17 | 74.36 | 68.38 |
|  | `a18_closed_500_c2` | 18.73 | 8288 / 18428 | 292 / 2346 | 1500.6 | 565.28 | 64.21 | 58.11 |
|  | `a0_open_500_c2` | 23.60 | 5986 / 18428 | 30 / 2468 | 1345.0 | 72.00 | 75.50 | 69.83 |
|  | `a0_closed_250_r0` | 23.65 | 4896 / 18428 | 5 / 2393 | 1150.9 | 38.40 | 75.11 | 69.69 |
|  | `a0_closed_500_r0` | 22.74 | 6307 / 18428 | 34 / 2423 | 1377.1 | 72.00 | 74.27 | 67.93 |
|  | `original_c2` | 24.15 | 5047 / 18428 | 17 / 2526 | 1137.8 | 72.00 | 76.87 | 72.02 |
|  | `original_r0` | 23.61 | 5714 / 18428 | 34 / 2489 | 1171.8 | 72.00 | 74.97 | 69.65 |

### 2. 开发集 `BodyRecovery(active_frames=24)` 关键读数（`body_recovery_summary.json`）

- **`mustc_dev`（3 场，4,509 轮）**：`co500_base` 在 `ted_767` 上出现 `630.68 s`（`657` 连续空轮）锁死，`co500_br24` 通过 `96` 次改选将其压至 `23.04 s`（`23` 连续空轮），3 场总产出正文由 `12,985` 字增至 `16,149` 字；`oo500` 最长停笔由 `73.92 s` 压至 `29.76 s`。
- **`clip`（40 片）**：`co500` 全空片 `1 → 0`，`XXL0 80.37 → 81.09`，`XXL_nb0_rw 76.26 → 76.41`；`oo500` 全空片 `2 → 0`，`XXL0 79.99 → 81.88`，`XXL_nb0_rw 79.04 → 78.52`。
- **`acl60_dev`（5 场）**：`co500_br24` 将 `max_gap` 由 `52.80 s` 压至 `16.32 s`、`hyp_null 3 → 0`、`LAAL -50.7 ms`（95% CI `[-93.8, +6.5] ms`）、`W (XXL_nb0_rw)` 点估计几乎持平（`72.78 → 72.77`，`ΔW -0.01`，95% CI `[-1.24, +1.34]`，区间跨零不等于无损认证），但 `active_frames=24`（`0.48 s`）门槛过低触发了 `199` 次提前吐字，导致 `raw XXL` 下降 `1.38` 分（95% CI `[-1.87, -0.95]`）、未加权 `Z (XXL0)` 下降 `1.01` 分（`78.57 → 77.56`，95% CI `[-1.64, -0.38]`）。该开关保持**默认关闭**，未进入测试集。

### 3. K6 预算/正交/校准与 EOS R2 核心结论

- **K6 预算曲线与正交消融（`k6_budget_summary.json` / `k6_ortho_summary.json`）**：`R=18` 在已测预算点中出现局部下降；同等 `7,265` 帧预算下随机打乱 `clip/shuffle`（`XXL0 78.86`）优于 K6 `full`（`77.67`）；`replay` 与 `hold` 的对照支持优先检查增尾（`1,627` 次），不能把差值归因于单一机制。K6 覆盖策略继续冻结为只读诊断器。
- **Vecalign 校准（`calibration_summary.json`）**：动态重跑 Vecalign 会使 `punct_only` 相对 `clean` 虚高 `+10.11` XXL、`omit25` 虚高 `+0.23`、`omit50` 仅降 `-0.29`（固定分组实为 `-59.24 / -23.99 / -38.36`）。多臂精细对比除主口径 `XXL_nb0_rw` 外仍需固定锚点分组复核。
- **EOS R2 数值核验（`eos_r2_complete.json`）**：全量 48 条流 `9,114` 次前向核验中，旧串行 CPU 求和超 `1e-4` 共 `887` 次，双侧稳定 FP32 最大差 `7.75e-7`，跨 `0.5` 阈值 `0` 次；末轮 `review` 提示救回 `0/48` 且在 `38/48` 流更短；`extend_ninth` 在 `acl60_dev` 令后续 12 轮正文由 `238` 降至 `182` 字，均已证伪不启用。


### 分项离线验证

在本目录运行 `python3 -S check_vc_results.py --arithmetic`，使用 Python 标准库核对汇总算术、恒等式、区间结构及公开文件哈希。另运行 `python3 check_vc_results.py --bootstrap`，需要 NumPy，以相同场次抽样分别复算 raw、Z、W 与 LAAL 的 10,000 次配对区间。两个命令分别报告验证范围。

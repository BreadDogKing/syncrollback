# SyncRollback：评审入口与结果 / Review guide

评审快照：2026-12-14。**请先读 [960 ms En→Zh 训练路线评审](runs/en_zh_960ms_lexical_choice_trial_20261214_r1/REVIEW.md)**：请判断是否值得做一次词项偏好对照，或应先改训练目标。新对照尚未运行，没有新候选放行。

方法的主问题是：在 LLM **实际重送旧音频帧数**相当时，选择性重听词边界能否比固定留尾更好？必须在接收轮核对非末轮旧帧、单列末轮，并在共享解码协议下报告质量与延迟。下列探索性结果没有回答这项主问题。

**Reviewer summary.** The native En→Zh SimulSense baseline completed ACL60 dev and eval. The tested 960 ms SFT candidates did not pass their quality/latency gates. The matched-budget comparison is not complete, and En→De lacks required assets in this snapshot. The package contains code and aggregate reports, not weights, datasets, or private review files.

## 评审顺序

1. **方法与标准：**[技术规范](PROPOSAL_TECHNICAL_SPEC.md)说明 Raw-KV 回滚、三通道探针、长停顿处理和非对称 EOS 归因；[设计理由与选头方案](SYNCROLLBACK_NEXT_STEPS_AND_DESIGN_RATIONALE_20261210.md)是早期方案，不是更新后的结果报告。
2. **复现：**[运行指南](README.md)和[资产来源](ASSET_SOURCES.md)给出依赖、模型版本和清单格式。核心实现在 [`proposed_modules/`](proposed_modules/)，训练、标定、推理及评分在 [`stage01/`](stage01/)，运行入口在 [`scripts/`](scripts/)。本地 E2E 用小模型与合成数据检查接口，不是 910B 质量验证。
3. **过程和结果：**以下按语言方向和证据等级分别列出；报告中提到但未上传的日志、权重、逐样本输出和语料保留在原实验环境。

## En→Zh

| 实验 | 可审阅结果 | 结论边界 |
| --- | --- | --- |
| 原生 SimulSense · ACL60 dev / eval | [dev 汇总](runs/simulsense_acl60_en_zh_20261209_r5/evaluation/dev/summary.json) / [eval 汇总](runs/simulsense_acl60_en_zh_20261209_r5/evaluation/eval/summary.json)：各 5 场；BLEU 40.95 / 40.40，XCOMET-XXL 0.7029 / 0.6701，LAAL-CA 5,792 / 5,861 ms。 | 原生基线；不是选择性重听结果，也不能和下面的短句回归集直接比较。 |
| 960 ms 接口和探索训练 | [8×910B 冒烟](runs/en_zh_960ms_smoke_20261210_r1/REPORT.md)、[4,096 窗 LoRA 小试](runs/en_zh_960ms_pilot_20261211_r1/REPORT.md)。 | 冒烟通过；小试质量未放行。 |
| 960 ms SFT v2 Stage A | [1,000 步正式训练与 35 条小样本回归](runs/en_zh_960ms_sft_v2_20261212_r3/STAGE_A_REPORT.md)。 | 五个检查点均未过门；该 35 条不是独立确认集。 |
| 短窗与欠译诊断 | [短窗 step500](runs/en_zh_960ms_short_window_step500_20261213_r1/REPORT.md)、[历史替换](runs/en_zh_sft_v2_history_swap_20261213_r2/REPORT.md)、[欠译恢复](runs/en_zh_960ms_recovery_onset_20261213_r1/REPORT.md)。 | 短窗恢复部分覆盖，但两项同卡延迟未达标；固定前缀欠译诊断不等于端到端改善。 |
| 匹配预算的正式比较 | 无可报告结果。 | 未执行独立 `confirm50`，未放行 200 条 Stage 1，不能声明选择性重听或 GRPO 的正式收益。 |

## En→De

[固定版权重与清单缺口](runs/stage1_en_de_assets_20261210_r3/REPORT.md)记录仅有已校验的适配器配置，缺少权重及同语向标定/测试清单。未完成真机评测，无 En→De 质量或延迟数字。

## 发布快照的测试

12 月 14 日增量：在独立发布检出中运行[三组定向 CPU 测试](runs/en_zh_960ms_lexical_choice_trial_20261214_r1/REVIEW.md)，12 项通过、1 项环境警告。未重跑全套或新 NPU 训练。

12 月 13 日基线：在离线 Ascend 镜像容器中、未挂载 NPU 运行 `python3 -m pytest tests/ -v`：174 项通过、10 项失败、9 项报错。17 项需要当时快照未包含的旧实验产物；另 2 项在该容器遇到 Ascend 运行时错误。此结果不等于全套通过，也不是新的 910B 实验。

## 发布范围

这里保留聚合报告、实验协议、配置和支撑代码。内网路径、主机名及调度配置用占位符替换，报告省略部分内部标识；涉及这些占位符的补充脚本须改用本地设置。未发布模型权重、训练与评测数据、逐样本运行输出、完整日志、盲评底稿或第三方基线源码（未核实再分发许可）；内置 OmniSTEval 保留其原许可。

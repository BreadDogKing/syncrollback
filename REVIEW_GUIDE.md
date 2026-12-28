# SyncRollback 阶段成果与评审索引

2026-12-14 · En→Zh · 960 ms · 冻结 `short_window_step500`

**建议暂缓扩大实验。** 等预算分配可以提高声学覆盖，但一次性复验的静音误留超限。两个翻译诊断均缺少足够证据证明动态分配能稳定改善按时补译。当前保留未合并原生推理，AlignAtt 仅用于诊断。原 Stage A 延迟判定不变，`pilot_200` 未启动，`confirm50` 继续封存。

## 留尾感知训练和五臂交叉评估

[第 500 步实测结论](runs/en_zh_960ms_retain_sft_20261215_r1/RESULTS.md)与[配对区间及完整指标](runs/en_zh_960ms_retain_sft_20261215_r1/RESULT_TABLES.md)覆盖两个底座、60 句和 900 条真实解码。新 C2 的严格按时正确数在自然组净增 1 词、困难组净减 5 词，等预算优势未能稳定复现。保持原准入判定。独立双语复核和听审仍待完成。

## 2026-12-15 更新

[合并历史强锚点句后的选头](runs/en_zh_alignatt4llm_20261215_r10/RESULT.md) 共 1,541 句，八头中七个保持一致。第八名随样本构成变化，尚无混合头组的独立评测。

[AlignAtt 实体选头与流式留尾](ALIGNATT_ENTITY_HEADS_RESULT_20261215.md) 在 1,000 条长句上选头，独立留出 41 条有效句的读回 TS 为 60.44%，旧 AlignAtt 八头为 32.07%。固定旧阈值回放时，3 个上限内的完整欠译词均未留够。五折重标定后，2,338 帧总计划下末行峰值可覆盖 3 个，但 13 个无尾段切点全部误留。请结合[匿名汇总复算脚本](runs/en_zh_960ms_alignatt_20261214_r1/check_entity_summary.py)审核证据边界。

[C2 四臂实测与结论](runs/en_zh_960ms_c2_translation_20261215_r1/REPORT.md) 已覆盖 40 场、60 条英中开发样本。等预算下严格完整覆盖在自然组净增 42 个、困难组净增 50 个。策略隐藏的 AI 初评中，按时正确两组均净少 1 个，待独立双语复核。请优先核对[配对表与质量延迟](runs/en_zh_960ms_c2_translation_20261215_r1/TABLES.md)、[审读边界](runs/en_zh_960ms_c2_translation_20261215_r1/REVIEW.md)、[开发曲线](runs/en_zh_960ms_c2_translation_20261215_r1/DEV_CURVE.md)和[同历史分叉](runs/en_zh_960ms_c2_translation_20261215_r1/WITNESS_RESULTS.md)。原准入判定保持。

## 2026-12-16 生成前留尾对照

[声学消融报告](runs/en_zh_960ms_predecode_retain_20261216_r1/REPORT.md)与[唯一主表及句末互斥三分类账本](runs/en_zh_960ms_predecode_retain_20261216_r1/PREDECODE_TABLES_r2.md)覆盖 180 条解码。在 `short_window_step500` 与 60 句英中开发样本上，生成前截短送入 LLM 的音频嵌入未见稳定按时翻译收益，且增加了短输入停笔与困难组等待延迟。Whisper 仍编码了截至切点的完整可见波形。短输入、已提交历史和等待行为共同变化，无法据此分离单一原因。两份 798 对已验收，[独立一致率与计分说明](runs/en_zh_960ms_predecode_retain_20261216/HUMAN_REVIEW.md)单列。47 条分歧已共同确认并[重算配对结果](runs/en_zh_960ms_predecode_retain_20261216/JOINT_REVIEW_RESULTS.md)。

实现范围是 `stage01/run_stage1_streaming.py`、`stage01/c2_translation.py` 与对应流水线回归测试。协议、实现核对和 910B 验证见[实施说明](runs/en_zh_960ms_predecode_retain_20261216/IMPLEMENTATION.md)及[解码协议](runs/en_zh_960ms_predecode_retain_20261216/PROTOCOL.md)。本快照未包含逐句记录、源音频、权重、盲态卡片或策略键。

在项目 CPU 容器中运行 `python3 -Bu -c 'import sys,pytest; sys.modules["bitsandbytes"]=None; sys.modules["torch_npu"]=None; sys.exit(pytest.main(["tests/","-q"]))'`，246 项通过。真实解码与 XCOMET-XL 验证在 Ascend 910B 上完成。


## 先看这四项证据

| 评审问题 | 实测及结论边界 | 证据 |
| --- | --- | --- |
| 同额重听能多覆盖多少跨块词？ | 在 128 场的 722 个自然切点上，C2 与 Fixed 各带入 5,847 帧。严格完整覆盖 392/522 对 220/522，差 +32.95 个百分点，按场配对的 95% 区间为 [+27.91, +38.11]。静音误留 6/89，超过 5% 上限。 | [三线结论](runs/en_zh_960ms_3track_20261214_r1/REPORT.md) · [24 个检查点与一次性复验](runs/en_zh_960ms_3track_20261214_r1/PROBE_TABLES.md) |
| 词界覆盖能带来及时补译吗？ | 独立 12 场，MFA 与 Fixed 各实收 388 帧。按零留尾、Fixed、MFA 的顺序，首次听完整词时正确 36、34、31 个，句末正确 39、38、38 个。42 个词中 3 个疑似音频错位。 | [逐臂分母、长度和案例](runs/en_zh_960ms_3track_20261214_r1/MFA_REPORT.md) |
| 推理加速能否用于统一比较？ | 14 轮同草稿提交结构一致。合并批量的 RTF 为 0.698–0.763，P95 为 1,258–1,342 ms，仍高于 960 ms 步长。历史 35 条中有 15 条改变译文，出现新错义。 | [同卡 ABBA](runs/en_zh_960ms_3track_20261214_r1/ABBA.md) · [语义差异表](runs/en_zh_960ms_3track_20261214_r1/SEMANTIC_AUDIT.md) |
| 读出已译位置能否推断未译尾段？ | AlignAtt 按场重选头后定位命中 176/179。联合策略误留全部 13 个无尾段对照。固定历史分叉中，离线语义参照与 Fixed 各实收 916 帧，按时正确 40/49 对 39/49，句末均为 44/49。 | [发现集、受控干预与分叉](runs/en_zh_960ms_alignatt_20261214_r1/REPORT.md) · [复现说明](runs/en_zh_960ms_alignatt_20261214_r1/REPRODUCE.md) |

## 如何核对结论

1. **先分清预算与观察单位。** 声学回放核对下一轮带入的旧波形是否覆盖词首到切点。翻译实验核对实际进入 LLM 的旧帧，首轮为零，计入末轮接收。固定历史分叉只干预一次，按全部 50 个切点计费，语义评分共同排除 1 个无法判定项。三类实验的分母不同。
2. **核对训练和选型。** 原池 2,239 场中，保守排除与确认保护并集重叠的 188 场。训练 1,846 场，开发 205 场。唯一合格候选 C 第 2 轮的严格召回为 473/522，旧模型为 184/522。两者使用的预算不同。等额收益只取 C2 与匹配的 Fixed。原 128 场的复验机会已用完。
3. **分开评估语义证据。** MFA 诊断的 39 个严格切点与 39 个可判定源词成员不同。AlignAtt 的固定历史分叉使用另一批样本。语义审读尚缺独立人工复核。长输入适应性、目标语序重排与延迟提交都是待检验的解释。
4. **检查实施记录。** 真实实验使用 Ascend 910B。三线阶段独立检出 CPU 回归 224 项通过，继承三线实现的 AlignAtt 阶段独立检出 227 项通过。两阶段均有 torchvision 图像扩展警告。真实数据、模型权重与逐句记录留在受控工作区。CPU 检查入口为 `python3 -m pytest tests/ -v`，运行时隔离了可选插件和设备导入。

## 从原始计划追溯到实测

| 节点 | 方案和实施记录 |
| --- | --- |
| 历史诊断 | [Stage A 短窗回归](runs/en_zh_960ms_short_window_step500_20261213_r1/REPORT.md) · [旧 Probe 实测](runs/en_zh_960ms_stage1_explore_20261214_r1/PHASE1_REPORT.md) · [覆盖口径修订](runs/en_zh_960ms_stage1_explore_20261214_r1/PHASE1_AUDIT_ADDENDUM.md) |
| 三线实验 | [合议意见与执行方案](CONSENSUS_REVIEW_AND_3TRACK_EXECUTION_PLAN_20261214.md) · [因果修订原协议](runs/en_zh_960ms_probe_causal_revision_20261214_r1/PROTOCOL.md) · [运行协议与短尾修订](runs/en_zh_960ms_3track_20261214_r1/PROTOCOL.md) |
| AlignAtt | [可行性与对齐头筛选计划](ALIGNATT_FEASIBILITY_AND_HEAD_SELECTION_20261214.md) · [实际完成范围和停止条件](runs/en_zh_960ms_alignatt_20261214_r1/REPORT.md) |

## 希望评审员判断的问题

- 静音误留超限后，是否应先在新独立样本上区分词界附近与长静音的错误，保留当前 5% 判据？
- 是否优先补充 35 帧内可完整重听的欠译词及已译完负例，独立双语复核后再评估留尾分配？
- 在统一未合并原生推理下，如何区分延迟提交、输入变长和更新声学表示对迟译的影响？

## 历史背景与复现入口

此前的[词项偏好方案](runs/en_zh_960ms_lexical_choice_trial_20261214_r1/REVIEW.md)已暂停。下列实验记录按各自阶段保留。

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

## 较早快照的测试记录

12 月 14 日增量：在独立发布检出中运行[三组定向 CPU 测试](runs/en_zh_960ms_lexical_choice_trial_20261214_r1/REVIEW.md)，12 项通过、1 项环境警告。未重跑全套或新 NPU 训练。

12 月 13 日基线：在离线 Ascend 镜像容器中、未挂载 NPU 运行 `python3 -m pytest tests/ -v`：174 项通过、10 项失败、9 项报错。17 项需要当时快照未包含的旧实验产物；另 2 项在该容器遇到 Ascend 运行时错误。此结果不等于全套通过，也不是新的 910B 实验。

## 发布范围

这里保留聚合报告、实验协议、配置和支撑代码。内网路径、主机名及调度配置用占位符替换，报告省略部分内部标识；涉及这些占位符的补充脚本须改用本地设置。未发布模型权重、训练与评测数据、逐样本运行输出、完整日志、盲评底稿或第三方基线源码（未核实再分发许可）；内置 OmniSTEval 保留其原许可。

英中盲审计分修订通过 248 项 CPU 测试。核验入口为 `python3 -m pytest -q tests/test_c2_translation.py` 和 `python3 -m pytest -q tests/`。评审可核对 c、l 的计分归宿、共同可判分母和按 talk 配对的区间。

## 2026-12-16 第一批执行


[旧 20 场机制诊断](runs/en_zh_960ms_syncrollback_dev_20261216_r1/STAGE1_ARCHIVE_DIAGNOSTICS.md)覆盖五组对齐头、46 句重叠窗口、固定历史下的四级覆盖规则和 30 个空轮。旧存档缺少块内 Ch1，本轮按冻结 Whisper 与 C2 在 CPU 上补算，并报告它与原切点记录的数值差异。逐句映射、音频、注意力矩阵和盲审键留在受控区。[公开汇总校验脚本](runs/en_zh_960ms_syncrollback_dev_20261216_r1/verify_archive_summary.py)只读取随包的汇总和排名表。

## 2026-12-16 第二批实现

[源侧双人回填](runs/en_zh_960ms_syncrollback_dev_20261216_r1/SOURCE_REVIEW_STATUS.md)和两份补表已核验，修复后的 40 场共 921 词、325 个非末轮切点。见[本次修订与验证](runs/en_zh_960ms_syncrollback_dev_20261216_r1/MIXED_CUT_RECEIPTS.md)。

[在线语义覆盖实现状态](runs/en_zh_960ms_syncrollback_dev_20261216_r1/STAGE2_IMPLEMENTATION.md)描述三种策略入口、严格 Readback 行核验、首步停止概率、KV 源帧映射及 CoverageState 账本。[关卡一和 910B 冒烟收据](runs/en_zh_960ms_syncrollback_dev_20261216_r1/GATE1_AND_910B_SMOKE.md)记录分步重算 L1、可信 Ch0 拆段对照、离线/在线 120 轮一致性、CPU 全套测试及 Ascend 910B3 三条样本技术冒烟。冒烟不是质量评估或六臂实验。五轮合成收据及两阶段盲审约定见[合成收据](tests/synthetic_coverage_receipts.json)和[D_dev 标注协议](runs/en_zh_960ms_syncrollback_dev_20261216_r1/DDEV_CANDIDATE.md)。

[候选集隔离汇总](runs/en_zh_960ms_syncrollback_dev_20261216_r1/split_audit_candidate_public.json)覆盖短窗和第二版微调集、C2 训练/标定/锁定开发集、旧 35、128 talk、旧声学 60、混合选头 1,541、旧 AlignAtt 20、pilot_200 及 confirm50 保护并集，talk 交集全为零。源侧共同意见已归档。五折均按锚点下限回退到 0.5，协议已冻结。40 场已完成解码和整句评分，见[实收预算与整句结果](runs/en_zh_960ms_syncrollback_dev_20261216_r1/DECODE_AND_QUALITY.md)。

## 验证与下一步

独立评审快照上的 CPU 测试命令为：

~~~bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -B -m pytest -p no:cacheprovider -q tests/
~~~

九套冻结解码覆盖英中 40 场，计分和 [P0 日志诊断](runs/en_zh_960ms_syncrollback_dev_20261216_r1/P0_DIAGNOSIS_RESULTS.md)已完成。[补充核账](runs/en_zh_960ms_syncrollback_dev_20261216_r1/P0_SUPPLEMENT.md)记录扩展区间和截断分支，[跨轮首步 EOS 表](runs/en_zh_960ms_syncrollback_dev_20261216_r1/P0_CROSS_TURN_EOS.md)列出 285 个后续非末轮切点的分层分母。历史快照的 283 项 CPU 测试与三条 910B 冒烟详见此前记录。

### 共同评议与空停核账

两批共同判断均已接收。前缀盲审锁定 51 项，完整信息共同复核 45 项。114 条恢复与双译记录按录音、切点和实际历史对齐。六次截断均推迟了有据内容，全部下一轮补回。另有六条抽中的不安全完整臂草稿未拦截。当前结论只限所审样本。

[第一步核账](runs/en_zh_960ms_syncrollback_dev_20261216_r1/P0_EVENT_AUDIT.md)复用九臂冻结日志，核对 48 段空停及 285 个转移。请评审判断是否暂缓开放段左扩限制，优先检查底座和音频历史。若要补证，请先确认可用的因果前词边界定义。第二步单变量配对解码待共同决定。

受控区运行 sha256sum --strict --check P0_3_SHA256SUMS 校验本次交付。48 段的原有 768 格与收据一致，补入的五列已用实际输入区间复核。工作簿、逐例译文和录音由协调人保管。

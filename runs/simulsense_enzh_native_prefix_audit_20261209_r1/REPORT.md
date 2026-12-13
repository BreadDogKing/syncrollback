# 2026-12-09 续接报告：SimulSense En→Zh 与 Stage 1 诊断

## ACL60 发布权重基线

- `scripts/run_native_simulsense_acl60_8npu.sh` 只给首场评分生成场次 TSV。按 `dev_0.source` 的 WAV 名选 `dev.tsv` 行，保持原始次序、字段、字节和行尾，写入 `evaluation/manifests/dev_0.tsv` 并保存 SHA-256。对齐、延迟、XCOMET、汇总使用同一 TSV；保留 InfiniSST 工作目录和严格覆盖检查。原生推理、权重、评分程序均未改动。
- 路由回归在修复前因首场收到全量 TSV 而失败，修复后通过。真实门禁重放：InfiniSST 仍拒绝单场预测搭配全 `dev.tsv`（缺四场）；新子集通过，其 104 个评分输入逐项等于单卡 r2。记录：`../simulsense_acl60_en_zh_20261209_manifest_preflight.AzmPrl/preflight.log`。
- `bash -n` 和聚焦测试 8/8 通过；固定 Ascend 镜像 `v1.0.10` 的 CPU 模式（Torch 2.6.0+cpu、Transformers 4.57.6、进程中隔离 `torch_npu`）全套 22/22 通过，只有不影响测试的 torchvision 图像扩展警告。见 `cpu_suite_r3.log`；这是 CPU 回归，不是 910B 整链验证。

| 范围 | 场数 / 参考行 | 评分状态 |
| --- | --- | --- |
| dev 首场 `2022.acl-long.268` | 1 / 107 | r3 推理输出有最终 EOS；单卡 r2 真实 XCOMET 覆盖 104 组，非正式 8 卡整链门禁 |
| dev 全量 | 5 / 468 | 原始完整清单，正式结果未生成 |
| eval 全量（文件名 `tst-COMMON`） | 5 / 416 | 原始完整清单，正式结果未生成 |

单卡 `job-179674506415971400214` 于 2026-12-09 00:02:23（UTC+8）`Completed`。这一场的分数：组级 zh BLEU 38.6002，XCOMET-XXL 0.70488，AL/LAAL 3224.08/3278.16 ms，计算感知 AL/LAAL 5835.17/5856.71 ms，RTF 0.4090。评分保留空译文组；BLEU 计入空对齐组，XCOMET 按有参考的组宏平均。源预测来自 r3，质量与延迟不是全量成绩，也不是同一 8 卡作业的重跑结果。见 `../simulsense_acl60_en_zh_xcomet_1npu_20261208_r2/summary.json`。

2026-12-09 09:41（UTC+8）核验，正式 8 卡 r4 `job-179672144108129674935` 仍是 `Pending`，pod 在 `review-npu-node` 为 `ImagePullBackOff`，无开始/结束时间。`vc describe` 未返回具体拉取原因，`vc update` 不支持换节点。保留原作业，不并发提交。r4 的命令指向共享 launcher；如自行启动，以它产出的 `evaluation/inputs.sha256` 验证版本。如确认旧作业终态失败，再以新目录排除该节点提交。正式验收必须有首场真实评分标记、任务分发与十场最终 EOS、两份有限且完整的汇总、致命日志扫描和 `evaluation/SUCCESS`。状态快照：`../simulsense_acl60_en_zh_20261209_manifest_preflight.AzmPrl/scheduler_20261209_094109.log`。本报告不含 En→De 结果。

## Stage 1：逐 ID、逐时间点对照

`compare.py` 以 ID 联结旧 `no_retain` 和原生前缀结果。15 个 manifest 记录字节一致，逐段验证原生 WAV 是原始音频相同区间的 16 kHz PCM，按相同音频结束时间对齐。旧版 88 轮、原生 89 个事件；`<样本 ID 已省略>` 最后两个原生事件都在 5.0 s，保留两事件及最终 EOS，不按行号强配。两路 15/15 有最终 EOS、0 空译文，原生没有删除事件。原生 14/15 样本在音频结束前已有输出，旧版 15/15；不是简单地全等到末轮。

- 重复 CJK 6-gram 命中：旧分块 8/15，原生 0/15；指标不覆盖所有短语级复读。`<样本 ID 已省略>` 的整句复读消失，`<样本 ID 已省略>` 不再反复提交句首并补全引歌含义。
- 有意义的重复要保留：`<样本 ID 已省略>` 英文两次说 “20 years”，原生译文相应保留两次“二十年”，不能统一按复读处理。
- 少复读不等于无漏译：`<样本 ID 已省略>` 原生漏掉 “in the handling of time”；`<样本 ID 已省略>` 漏掉 “better”；`<样本 ID 已省略>` 漏掉 “and I moved on”；`<样本 ID 已省略>` 也未提交最后的 “It's fine”。这是样例核查，不是正式漏译率估计。
- 15 条诊断的 BLEU/chrF：旧分块 12.09/16.07，原生 20.62/18.76，旧单轮 24.42/21.02。原生同时改变流式策略和解码，不能定位 Raw-KV 复读的因果机制，也不能用平均分绕过逐轮和覆盖门槛。

逐轮产物：`paired_turns.jsonl`、`comparison_pass.log`、`verified.sha256`。原生作业 `job-179674515840074753151` 为 `Completed`。单卡 XCOMET、原生前缀、旧 Stage 1 诊断的来源清单校验通过，所扫描的致命日志标记均未匹配。维持当前 Stage 1 决策：不重标 Top-8、不启动全量比较或训练；预算的发起轮/接收轮对账与文本截断可比性均未验证。

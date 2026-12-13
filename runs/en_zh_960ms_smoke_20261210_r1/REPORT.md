# En→Zh 960 ms 8×910B 冒烟验收

**通过硬件冒烟；不通过质量放行。** `job-179690392766922065154` 在 `review-npu-node` 使用 8×Ascend910B3，2026-12-10 19:58:52 启动、20:12:32 终止为 `Completed`（CST）。严格致命扫描零命中。

- 用户指定 train TSV 派生 8 个逐轮复核窗、133 轮和 23 个空标签。每 rank 各处理 1 窗，共 1 个优化步，8 条损失有限（2.661855–5.133047），rank 账本恰好覆盖 8 条。语音投影和 Whisper 不变；仅导出增量 LoRA 权重，非可续训检查点。
- LoRA 权重 SHA-256 `7b00b2b92f76bce9efac26c17530b2415faa115953c078b85262f1e09c6ec6bb`，与 `verified_training.json` 一致。运行镜像复验 50 项提交输入及 pinned wheels；CPU 回归 81 项通过、1 警告。
- 另 4 个 talk 互斥窗，base 和回读臂各 4 个预测 / 94 轮，均走 960 ms、每轮 48 帧，旧帧重送为 0、无外部截断、94/94 轮自然 EOS，4/4 末轮自然 EOS。两臂均无整窗空译文；独立于训练集，但不是指定 dev 或 15+20 质量门槛。

| 仅供诊断 | 同协议未训练 base | 一步 LoRA 回读 |
|---|---:|---:|
| 非末轮应等而仍写 | 12/12 | 12/12 |
| 非末轮应写而写 | 78/78 | 78/78 |
| 末轮应写而写 | 4/4 | 4/4 |
| 字面复读（重复中文 6-gram） | 4/4 | 4/4 |
| BLEU / chrF | 18.25 / 21.69 | 17.48 / 21.20 |

这些是短训后自由解码下的诊断，不能替代同前缀停笔对照，也不能用于推广或否定长期训练。保留现有原生基线；协议未冻结，不启动 Top-8、200 条五臂或长训。下一步是确定可扩展的独立锚点审核是否能在已知负例上检出提前释放、在已复核样本上不误杀；再准备带独立开发留出的正式候选清单，不能用术语筛查未命中直接放行。

证据：`npu_run/smoke/verified_training.json`、`npu_run/readback_verified.json`、`readback_diagnostics.json`、`npu_run/run.log`、`monitor_terminal.log`、`fatal_scan.log`。已确认的提前释放与最小后移反事实见 `runs/en_zh_anchor_screen_20261210_r1/REPORT.md`。

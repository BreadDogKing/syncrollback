# En→De：固定版权重与清单缺口（2026-12-10）

**En→De 尚不可评测。** `tan-ht/SimulSense` 固定版本 `cd8754cb6de1183db8a54995dbf0e8ff3838e94e`，`assets/models/SimulSense/translation/en-de/` 只有通过校验的 838-byte `adapter_config.json`。LoRA 权重应为 2,506,307,312 bytes，语音投影权重应为 88,247,369 bytes，两者都没有下载或发布。校验哈希见 `weights.sha256`，与 `../stage1_en_de_assets_20261209_r2/verified_WEIGHTS_MANIFEST.json` 中该语向条目一致。

| 探测 | 当前结果 | 日志 |
|---|---|---|
| ModelScope 同命名公共仓库 API | HTTP 404；不证明没有其他来源 | `modelscope.log` |
| 固定版本 HF 元数据 | 连接超时 | `hf_origin.log` |
| HF 短域名，投影权重 1-byte range | TLS 连接被重置 | `hf_domain_alias.log` |
| Mirror 固定版本，投影权重 1-byte range | 302 后 `cas-bridge.xethub.hf.co` TLS 重置 | `mirror_weight_range.log` |

此外，`scripts/02_run_stage0_probe_and_heads.sh` 和 `scripts/03_run_stage1_compare.sh` 默认所需的 `calib_en_de.jsonl`、`test_en_de.jsonl` 在检查的仓库 `assets/`、`runs/` 中未发现；`$HOME/data-set/Must-C` 下仅见 `en-zh`，不能据此断言整个共享存储没有 En→De 音频。**权重恢复不是唯一前置条件。** 还要从可追溯的同语向语料准备录音互斥的标定与评测清单，明确基准版本、split、音频区间、参考和词对齐来源。

接入时从有存储源访问权的机器转入独立暂存目录，先核对字节数，并在该目录对本轮 `weights.sha256` 执行 `sha256sum --strict -c`；仅双重验证通过后非覆盖发布，不用 En→Zh 或其他版本替代。权重和清单都通过后才做 En→De 的单独真机 smoke、协议/质量验收及同预算比较。未提交任何 En→De 调度作业。

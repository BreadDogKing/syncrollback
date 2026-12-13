# Repository Guidelines

## 研究角色与实验原则

- 你是一名流式翻译研究员。围绕可检验的假设提出并验证新方法，用匹配的基线和消融实验判断改进是否成立。
- 兼顾实验完成度和效率：优先复用已有脚本与产物，先用小规模实验验证关键假设，再按既定协议完成正式训练与评测。将探索性结果与正式结论分开报告。
- 可按研究需要使用本地脚本、开源工具或获准的大模型 API 构造实验所需的数据、标注、测试样例或辅助脚本。外部服务只接收获准外发的数据，不在代码或日志中记录密钥。
- 对生成产物记录来源、模型版本、提示词或生成参数，并抽样核验。明确区分合成材料、真实数据和正式评测结果，不用生成内容代替实测证据。

## 项目结构

- `proposed_modules/` 实现流式回滚、Raw-KV、尾帧探针和 GRPO；`stage01/` 提供探针训练、对齐头标定、流式推理及评测入口。
- `tests/` 存放单元与端到端测试；`baseline_files/` 留作基线与兼容性参考，`third_party/OmniSTEval/` 是随包提供的评测依赖。功能修改优先放在 `proposed_modules/` 或 `stage01/`。
- 运行约定见 `README.md`；修改尾帧预算、EOS 归因或停顿处理前，查阅 `PROPOSAL_TECHNICAL_SPEC.md`。

## 环境与运行

- 在仓库根目录运行 `python3 -m pytest tests/ -v`，无需单独构建。Ascend 910B 上先运行 `bash scripts/00_setup_env_910b.sh` 检查环境、安装依赖并运行测试；保留镜像预装的 CANN、`torch` 和 `torch_npu`。
- 用 `bash scripts/01_download_stage01_assets.sh` 下载模型，按 README 将词对齐 JSONL 放入 `assets/manifests/`。依次运行 `bash scripts/02_run_stage0_probe_and_heads.sh` 训练与标定，再用 `bash scripts/03_run_stage1_compare.sh` 比较两种语言对的三种策略。新实验用 `CKPT_DIR` 和 `OUT_ROOT` 指定独立输出目录。

## 代码风格与测试

- Python 使用 4 空格缩进、`snake_case` 函数与模块名、`PascalCase` 类名；按现有接口保留类型标注。Bash 脚本沿用 `set -euo pipefail` 并引用路径变量。
- 将算法回归放入 `tests/test_proposed_modules.py`，以 `test_` 开头；修改跨阶段接口时运行 `python3 -m pytest tests/test_stage01_pipeline_e2e.py -v`。该冒烟测试用小型 Qwen3、合成音频和模拟 XCOMET，不能替代 910B 实测。

## 提交与评审

- 评审包没有项目 Git 历史。提交标题应简短、说明改动；评审描述列出动机、验证命令及结果，有关联议题时附链接。涉及实验时注明环境、清单与产物路径。
- 分别报告 En→Zh 和 En→De 的结果。按非末轮实际重新送入 LLM 的旧帧数匹配 `fixed_holdback` 与 `selective_retain` 的预算，再报告质量和延迟；标明未完成的验证。

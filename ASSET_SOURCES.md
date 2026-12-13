# SyncRollback 评审包：资产来源

核查日期：2026-12-07。以下区分发布入口、文件元数据与实际访问；本次调研未下载权重或语料归档，未核验大文件字节或加载结果。

## 原始基准与词级对齐

| 资产 | 第一手来源与核查结论 |
| --- | --- |
| **MCIF** | FBK 原始多模态指令基准：[论文 v4](https://arxiv.org/abs/2507.19634v4)、[`FBK-MT/MCIF`](https://huggingface.co/datasets/FBK-MT/MCIF)。同一发布方的语音翻译重打包 [`FBK-MT/MCIF-ST`](https://huggingface.co/datasets/FBK-MT/MCIF-ST) 提供 `ST_long/test` 和 `ST_short/test`（同一批 21 场、919 段），有 En→De/It/Zh 和段级 `offset`/`duration`，没有日语参考或词起止字段。[IWSLT 2025 同传任务](https://iwslt.org/2025/simultaneous#test-set) 另列含 En→De/Zh/Ja 的 MCIF 测试入口（FBK SharePoint，本次未核验归档）；日语不能从 HF 通用版推定。 |
| **ACL 60/60** | [ACL Anthology 官方 Dataset ZIP](https://aclanthology.org/attachments/2023.iwslt-1.2.dataset.zip)，见[论文页](https://aclanthology.org/2023.iwslt-1.2/)及[论文 §3](https://aclanthology.org/anthology-files/pdf/iwslt/2023.iwslt-1.2.pdf#page=5)：原始 dev/eval 各 5 场，分别 468/416 句，覆盖 En→Zh/De/Ja。论文记载以 `whisper-timestamped` 做词级强制对齐并人工复核；已确认这一制作步骤，未确认 ZIP 是否分发可直接导出的逐词起止。赛事另链的 YAML 是[音频/评测分段信息](https://iwslt.org/2025/simultaneous#english-to-x)，不能视为逐词标注。 |
| **MuST-C** | [FBK 官方入口](https://ict.fbk.eu/must-c/)；[原论文 §2](https://aclanthology.org/N19-1202.pdf#page=2)说明初版含德语、不含中日语，构建时使用 Gentle，产出的 YAML 记录句级起点与时长。[IWSLT 2022 官方说明](https://iwslt.org/2022/offline#allowed-training-data)对 En→De/Zh/Ja 均指向 FBK 的 **V2**。本次未能确认 FBK 入口的实际下载可达性，也未找到官方分发的逐词起止；不能把访问失败写成已下架。评审包未指定 MuST-C 的版本或 split，复现时须显式记录。 |

**评审包原始清单未确认公开。** `README.md` 要求另备 `probe_train.jsonl`、`calib_en_{zh,de}.jsonl` 和 `test_en_{zh,de}.jsonl`，未指定其语料版本、样本列表或生成流程；未找到这五份可直接对应的官方清单。`words[].{word,start,end}` 是英语源语在对应音频时间轴上的词起止，不是目标语词对齐，也不是译文重分段。[SimulSense 数据文档](https://github.com/Tan-ht/SimulSense-ST/blob/main/docs/data.md)明确不随包分发音频、转录或私有标注；其中 `<seg>` 是语义单元边界，不等同于逐词时间戳。

**替代与派生应分别标记。** 保留官方音频、参考和 split，使用 [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/en/latest/user_guide/workflows/alignment.html) 对齐英语转录再转成词时间戳，属于“原基准 + 派生对齐”；[WACO 作者流程](https://github.com/owaski/WACO#forced-alignment)给出 MuST-C v1.0 En→De 的实例。[Meta CoVoST 2](https://github.com/facebookresearch/covost#getting-data) 的 Common Voice v4 音频/转录与 `en_de`、`en_zh-CN` 翻译 TSV 可作 Stage 0/1 替代，原 TSV 不是词级时间标注；它不是三个原基准的复现。记录语料版本、语向、split、样本 ID、对齐工具/模型版本和清单 SHA-256；训练/标定与测试按原始录音隔离。

## 模型仓库与可固定版本

| 用途 | 发布方仓库与 revision | 可用性证据 |
| --- | --- | --- |
| Whisper 编码底座 | [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) · `06f233fe06e710322aca913c1bc4249a0d71fce1` | 官方文件树列出 `model.safetensors` 及配置、预处理和 tokenizer 文件。 |
| Qwen 翻译底座 | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) · `b968826d9c46dd6066d109eabc6255188de91218` | 官方文件树列出分片 `model-*.safetensors`、索引、配置和 tokenizer 文件。 |
| SimulSense 翻译检查点 | [`tan-ht/SimulSense`](https://huggingface.co/tan-ht/SimulSense) · `cd8754cb6de1183db8a54995dbf0e8ff3838e94e` | [作者模型文档](https://github.com/Tan-ht/SimulSense-ST/blob/main/docs/models.md)指定该仓库及两个底座。[镜像 API 元数据](https://hf-mirror.com/api/models/tan-ht/SimulSense?blobs=true)在核查时返回该提交、`private: false`、`gated: false`；`translation/en-zh/` 与 `translation/en-de/` 各列 `adapter_config.json`（838 B）、`adapter_model.safetensors`（2,506,307,312 B）、`model.pt`（88,247,369 B）。同一列表包含 `WEIGHTS_MANIFEST.json`、`SHA256SUMS`；此处仅确认列名。官方 HF 从查阅主机连接超时，不表示未发布；镜像只作独立元数据证据，不是替代模型。 |
| XCOMET 评测 | [`Unbabel/XCOMET-XL`](https://huggingface.co/Unbabel/XCOMET-XL/tree/main/checkpoints)（Stage 1 默认）、[`Unbabel/XCOMET-XXL`](https://huggingface.co/Unbabel/XCOMET-XXL/tree/main/checkpoints)（备选） | 官方文件树均列 `checkpoints/model.ckpt`，但两仓均需登录并接受访问条件。只核实到 `main` 文件入口，未固定提交；获授权后记录实际 Git SHA，不把 `main` 当可复现版本。 |

以上三个 SHA 是本次可定位的快照，并非已证明的训练时版本。复现引用使用完整 SHA（HF [revision 文档](https://huggingface.co/docs/huggingface_hub/guides/download#download-a-single-file)）；SimulSense 按语向保留路径，并用发布者清单校验字节，不以目录可列代替完整性验证。

## 本机实测（2026-12-07）

- 现有底座：`~/models/whisper-large-v3/model.safetensors`（3,087,130,976 字节）、`~/models/Qwen3-8B/pytorch_model.bin`（16,381,609,910 字节，ZIP 目录及张量元数据项可读）。运行时可用 `WHISPER_PATH`、`QWEN_PATH` 指向所在目录，无需重下。只做了文件级检查，未加载模型验证，未证明本地 Qwen `.bin` 与官方分片的逐字节对应关系。
- 评测缓存：`~/.cache/huggingface/hub/models--Unbabel--XCOMET-XL/snapshots/6a123c5e8e6dccab25e5fcffa3c8b417abadb462/checkpoints/model.ckpt` 已存在（13,943,384,935 字节）；未运行评分器。
- SimulSense：保存了 `assets/models/SimulSense/` 下的 `SHA256SUMS`、`WEIGHTS_MANIFEST.json` 及中德两个 `adapter_config.json`；后 3 文件通过发布者清单的 SHA-256 校验。两份 `adapter_model.safetensors` 与两份 `model.pt`（合计约 5.19 GB）均缺失。直连 HF 超时，镜像权重链接跳转到 `cas-bridge.xethub.hf.co` 后连接重置，放开沙箱重测仍收到 0 字节；未找到同一仓库的 ModelScope 发布。
- 数据：五份原始 JSONL 都未找到。`FBK-MT/MCIF-ST` 镜像能列出音频，但探测首个 WAV 也在 Xet 跳转后收到 0 字节；未下载语料或生成替代清单。启动 Stage 0/1 前，仍需补齐原始清单或声明独立的数据与对齐方案。

在能访问 HF 权重存储的环境补下载 SimulSense（不要重复下载已有的底座）：

```bash
hf download tan-ht/SimulSense \
  --revision cd8754cb6de1183db8a54995dbf0e8ff3838e94e \
  --include 'translation/en-zh/*' 'translation/en-de/*' SHA256SUMS \
  --local-dir assets/models/SimulSense
(
  cd assets/models/SimulSense
  awk '$2 ~ /^translation\/en-(zh|de)\//' SHA256SUMS | sha256sum --strict -c -
)
```

### 英→中备用路径复查（2026-12-07）

- `hf-mirror.com` 的 Git LFS batch 为 `model.pt` 返回 `us.aws.cdn.hf.co`，与原始 Xet 下载的域名不同。该 CDN 的实际字节探测仍在 TLS 连接时被重置（放开沙箱复测，0 字节）；`beta.hf-mirror.com` 也转到同一 CDN。
- ModelScope 搜索 `Name=SimulSense` 返回 0 项，同一查询接口用 `Qwen3-8B` 做正对照有结果。HF 模型名称搜索只显示作者仓库；已检查的本机缓存和共享模型目录未找到对应副本。其他公开镜像的探测没有返回权重字节，不能据此断言这些站点不收录此仓库。
- 两份英→中权重仍未落盘。若集群提供可用的出网节点，可直接下载到共享路径；否则在可访问 HF 文件存储的机器执行以下命令，再按原目录结构传回项目。不要重复下载英→德或两个底座。

```bash
HF_ENDPOINT=https://huggingface.co hf download tan-ht/SimulSense \
  translation/en-zh/adapter_model.safetensors translation/en-zh/model.pt \
  --revision cd8754cb6de1183db8a54995dbf0e8ff3838e94e \
  --local-dir assets/models/SimulSense
(
  cd assets/models/SimulSense
  awk '$2 ~ /^translation\/en-zh\/(adapter_model\.safetensors|model\.pt)$/' SHA256SUMS |
    sha256sum --strict -c -
)
```

## 本地 MuST-C 英→中 Stage 0/1 数据包（20261207_r1）

清单目录：`assets/mustc_en_zh_20261207_r1/`。这是用现有本地 MuST-C 英→中副本构建的实验输入，不是评审包作者未随附的原始清单；本地语料副本未与官方归档逐字节核对。音频引用 `~/data-set/Must-C/en-zh/data/` 的 16 kHz 原 WAV，保留 TSV 的原始采样偏移和时长，不截除前导静音。三个 split 的演讲和样本 ID 互不相交。

| 文件 | 来源 | 样本 | 演讲 | 有词时间戳 |
| --- | --- | ---: | ---: | ---: |
| `probe_train.jsonl` | `train.tsv`、train MFA TextGrid | 4096 | 2239 | 4096 |
| `calib_en_zh.jsonl` | `dev.tsv`、dev MFA TextGrid | 500 | 10 | 500 |
| `test_en_zh.jsonl` | `tst-COMMON.tsv` 全部句段，顺序不变 | 2841 | 27 | 2765 |

训练和标定按 `sha256("syncrollback-mustc-r1:" + id)` 排序取有效样本；时长约束 0.1–30 秒、源文和译文非空、词区间有效、TextGrid 与原句段时长相差不超过 1 毫秒。测试集仍是句段级输入，不代表整场流式或 Stage 3 长音频评测。所有清单逐行验证了原始 TSV 的 ID、音频、采样区间和双语文本，并检查了时间戳及 SHA-256。

测试集用 MFA 2.0.0 和本地 `english_mfa_v221` 词典/声学包生成对齐。TextGrid 导出因 `praatio` 接口不兼容卡住（退出码 143），JSON 导出因 Kaldi 的词边界表为空失败（退出码 1）；两轮日志和中间产物均保留。使用 `ali-to-phones` 从第二轮保存的对齐恢复音素时间，并用 `recover_test_words.py` 按词典仅接受唯一的词边界划分。`alignment_workdir.txt` 指向原日志、SQLite 和 CTM。此为派生标注，不是人工校验金标；未生成 `target_gloss`。

76 段无词时间戳：47 段为非语音标记、17 段有歧义、12 段缺少音素对齐。它们仍在测试清单中，`words` 置空并保留 `word_alignment_status`；具体 ID 见 `test_en_zh.alignment.json`。在 2703 段存在非末尾 1 秒切点的样本中，30 段没有词级对齐。翻译质量和延迟评测使用全部 2841 段；词边界指标只能对有标注子集报告，不能把未标注样本视为未发生错误。

同时，上传的 `translation/en-zh/adapter_config.json`、`adapter_model.safetensors`、`model.pt` 均通过发布者的 SHA-256 校验。没有进行 910B 模型加载、训练或评测。英→中运行时将 `MANIFEST_ROOT` 指向本版目录，并使用单语向 Python 入口；默认双语脚本仍会要求德语输入。

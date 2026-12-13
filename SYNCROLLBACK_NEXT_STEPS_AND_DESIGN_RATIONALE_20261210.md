# SyncRollback 下一步执行建议、设计原因与选头方案汇总（2026-12-10）

基于 `syncrollback_results_20261210` 快照的全部实验日志、源码核查与近三年（2024–2026）顶会流式语音翻译文献调研，本文档汇总当前项目的**核心架构判断、前期问题根因、分块与数据构造策略、多轮 SFT 长训练改造清单，以及 1,500 条高质量对齐头选头与验收方案**。

---

## 一、核心架构判断与机制原因

### 1. 为什么必须坚持“多轮对话式（交错追加）流式翻译”？
- **原生 `SimulSense` 与 `AlignAtt4LLM` 的真实机制**：
  - 原生 `SimulSense`（`simulsense_processor.py`）虽然使用了 Qwen3 Chat 模板外壳，但只缓存了 `<|audio_start|>` 之前的 `System Prompt`（`base_cache`），**每一轮出字都把第 0 秒至今的全部音频拼接重算，丢弃上一轮音频与译文 KV，并删掉末尾 EOS 做单轮 Assistant 前缀续写**。
  - 在单向因果注意力（Causal LLM）中，单轮格式的序列顺序是 `[音频_1, 音频_2, ...] -> [译文_1, 译文_2, ...]`。新到达的 `音频_2` 必须插在已生成的 `译文_1` **前面**，导致 `译文_1` 的位置编码与注意力上下文全部改变，**KV Cache 物理上无法增量复用**，计算开销随轮次呈 $O(K^2)$ 增长——这正是原生 `SimulSense` 基线在 ACL60 En→Zh 上 `CA-LAAL`（`5861.2 ms`）比纯延迟 `LAAL`（`3116.1 ms`）慢出 **2.75 秒** 的根本原因。
- **多轮交错追加的物理必要性**：
  - 只有采用多轮对话交错格式 `[User: 音频_1] [Asst: 译文_1] [User: 音频_2] [Asst: 译文_2] ...`，新音频块才是**追加在历史译文之后**的，历史已提交音频和译文的 Raw-KV 才能永久锁死、零重算。
  - 同时，只有当历史音频一旦写入 KV 就不再全量重算时，**“在写入 KV 前识别边界风险尾帧、推迟写入并留到下一轮重听”** 这一核心科学问题与预算对照实验才物理成立。

### 2. 为什么没有现成“压缩比 = 1 + 支持多轮对话”的开源权重，但我们不缺底座？
- **开源模型核查结论**：
  - `InfiniSST / HPO / RASST`：支持多轮对话，但语音侧带 2 层 `stride=2` 卷积（**4× 压缩，80 ms/token**）；
  - `EASiST`：交错控制符流式，带 3 层 `stride=2` 卷积（**8× 压缩，160 ms/token**）；
  - `SimPOTrans`：与 `SimulSense` 同作者、完全同架构（`Whisper-large-v3` + **`1× LayerNorm+2-MLP Adapter`（20 ms/token）** + `Qwen3-8B LoRA`），支持多轮对话，但未开源权重；
  - `tan-ht/SimulSense`：已开源高水平第一阶段离线 ST 权重（ACL60 En→Zh `BLEU = 40.40, XCOMET-XXL = 0.6701`），且 **Adapter 压缩比严格为 1（20 ms/帧）**。
- **原因与优势**：所有多轮流式语音大模型（如 `InfiniSST` Stage 1→Stage 2）本来就是“**第一阶段离线跨模态对齐 + 第二阶段多轮轨迹 SFT**”两步训成的。`tan-ht/SimulSense` 已经完成了最耗算力的第一阶段；我们只需在其上完成干净的第二阶段多轮 SFT，即可获得与基线 **100% 同源公平（Apple-to-Apple）** 的 `1× 压缩 + 多轮对话` 底座。

### 3. 为什么“把未译/半截尾音频挪到下一轮输入”在质量上优于“直接留在上一轮旧 KV 里”？
即便多轮对话保留了历史 KV，推迟写入未处理完的尾帧并拼入下一轮开头重新输入，仍有两项留在旧 KV 中无法获得的物理收益：
1. **修复 Whisper 右边界截断退化与跨块词组断裂（编码器侧）**：
   - Whisper 是 32 层**双向**编码器。不仅被一刀劈开的**半截词**（如 `inter-` / `-national`）锁进旧 KV 后表征残缺，紧贴切点右边界的未译词（如跨块短语 `"Federal"` + `"Reserve"` 的前半词）在上一轮编码时也处于**零右上下文**的边界退化区；挪到下一轮在原始波形上拼接重过 Whisper，才能恢复完整双向上下文与协同发音特征。
2. **消除对话分隔符隔断与多轮近因偏置导致的跨轮漏译（LLM 侧）**：
   - 若未译尾词留在 `User_k` 的 KV 中，它与下一轮的后续语音之间会隔着一整段 `[Asst_k: 译文_k <|im_end|> <|im_start|>user <|audio_start|>]`；多轮模型天然优先关注当前轮 `User_{k+1}` 音频（Recency Bias），极易把留在上一轮末尾的未译词当作“已处理历史”而**跨轮漏译**。
   - 将未译尾帧挪入 `User_{k+1}`，可保证已封存进 KV 的历史轮满足 **语义对齐约束**（已封存语音 ↔ 已输出译文严格对应，既防跨轮漏译，又防重喂已译词引发复读）。

### 4. `Probe` 与 `AlignAtt / Fast-DOA` 的分层定位（进可攻、退可守）
- 在多轮持久化 KV 架构中，读写停笔已由多轮 SFT/RL 训练出的模型内生 `EOS` 负责，历史完整词也有旧 KV 兜底，因此 `AlignAtt` 不再像传统无 KV 架构（`StreamAtt`）那样是“没有就 100% 漏译”的生死线，而是一把**双刃剑增益项**：
  - **若对齐头精准**：能把完整但未译的尾词也准确移入下一轮，进一步减少跨轮漏译；
  - **若对齐头失准**：一旦误把**已译完的词**挪入下一轮重喂，反而直接诱发跨轮复读。
- **设计决策**：
  1. **`Probe-only`（50Hz 声学探针选择性留尾）作为保底核心主干**：只抓半截词与紧邻切点边界，F1 高、无选头噪声、不会误搬长段已译词，且与 Adapter 压缩比无关；
  2. **`Probe + Fast-DOA` 作为受硬门控保护的增强消融项**：仅当多轮 SFT 底座上的新版对齐头通过第四节的 **1,500 条严格验收门槛** 后才启用，在 Stage 1 中直接实测 `no_retain` vs `fixed_holdback` vs `Probe-only` vs `Probe + Fast-DOA`。

---

## 二、分块长度选择与原因：锁定 `960 ms`（48 帧 / 15,360 采样点）

- **不选 `≤ 500 ms`（如 320ms / 480ms）的原因**：
  1. 英语正常语速约 2.5–3 词/秒（实词长 300–450 ms），过短分块导致绝大多数切点都劈在词内，“选择性留尾”退化为“每轮都留尾”，无法与固定留尾拉开区分度；
  2. 空等轮激增，多轮 Chat 模板 token 开销翻倍，拉高 `CA-LAAL` 并损害连贯性。
- **不选 `≥ 2000 ms` 的原因**：
  1. 块采集固有延迟过高，在低延迟区间失去竞争力；
  2. 单块含 5–7 个词，边界半截词占比被稀释，重听纠错对整句指标的边际贡献变小。
- **选定 `960 ms` 的 4 个理由**：
  1. **区分度甜点**：每块约 2–3 个英文词，约 40%–55% 切点落在词中/残缺边界，另一半落在词尾/停顿，最能检验“等重听预算下把预算花在刀刃上 vs 每轮固定平摊”；
  2. **帧对齐零误差**：50 Hz（20 ms/帧）下恰好为 **48 帧**（能被 2, 3, 4, 6, 8, 12, 16, 24, 48 整除）；配合单轮最大留尾 `35 帧 (700 ms)`、平均重听预算 `10–15 帧 (200–300 ms)` 比例极佳；
  3. **资产完全兼容**：与 `InfiniSST` 标准步长及服务器盘上现成的 10 万条 `960ms` 轨迹文件完全一致；
  4. **多延迟扩展简单**：训练时可用 `80% × 960ms + 20% × 1920ms（相邻两块合并）`，推理时直接用 `1× (960ms)` 和 `2× (1920ms)` 画出完整质量–延迟曲线。

---

## 三、当前唯一优先下一步：修好数据与 4 处代码限制，跑通 10 万条 `960 ms` 多轮 SFT 底座

### 1. 前期 `en_zh_multiturn_sft_20261209_r1` 崩盘（BLEU `1.10`，末轮 `34/35` 空输出）的确切代码根因
1. **未对齐词前缀锁死 Bug（最致命）**：
   - `stage01/prepare_multiturn_sft.py:207` 写了 `ready = max((source_end_samples[index] for index in indices), default=total_samples)`，紧接着第 208 行 `release_sample = max(release_sample, ready)`。
   - **后果**：中文句首只要出现第 1 个无直接词对齐的虚词/增译词（`indices` 为空），`ready` 就变成整句末尾 `total_samples`，并通过前缀 `max` 把**该词之后整句话的所有词全部锁死到最后一轮**！导致 `3,147 / 4,096`（**76.8%**）样本直到末轮前全为空，非末轮 `62.4%` 全在训“无脑输出空 EOS”。
   - 同时，4,096 条原始 MuST-C 字幕未清洗（`57.9%` 含 TED 折行中文假空格、69 条未读说话人前缀、84 条舞台括号、破损双引号转义）。
2. **末轮流结束不可观测 Bug**：
   - `proposed_modules/backbone_simulsense.py:320` 与 `stage01/train_multiturn_sft.py:69-80` 中，最后一轮与中间轮的 user prompt **逐字节完全相同**，没有任何 `[END_OF_SPEECH]` 提示。模型既学了 62.4% 概率直接出空 EOS，又在末轮看不到音频已结束的信号，导致末轮 `34/35` 继续吐空 EOS。
3. **Whisper 0ms 孤立块声学退化**：
   - `en_zh_acoustic_gate_20261209_r1` 已实证：`0ms` 左上下文孤立块导致零样本 BLEU 仅 `14.24`（对比单轮全句 `24.42` 损失 10 分 BLEU），且强加 `--whisper-padding-mask` 会进一步跌至 `8.38 / 4.14`。

### 2. 数据准备与近三年论文最佳实践（先体检现成 10 万条，按需重建轨迹）

#### (A) 先花 10 分钟在 CPU 上体检服务器现成两份 10 万条语料
`sft_existing_trajectory_join.log` 已确认服务器存在：
- `train_comet_high_v3_mfa_word_chunk_traj_30_cache.tsv`（**101,464 行**）
- `train_nospeaker_traj_30_960ms_20260805.tsv`（**114,810 行**）
> **注**：这两份文件与单句 `train.tsv` 做精确起止区间匹配为 `0` 是正常的，因为 `_traj_30` 按 `InfiniSST` 规范将同一 TED 演讲的多句拼接成了 `30 × 960ms = 28.8s` 的长音频窗口。

**4 项必查体检指标**：
1. **零测试泄漏**：`talk_id` 与 `dev`、`tst-COMMON`、`ACL60` 交集必须为 `0`；
2. **健康等待率**：非末轮空输出占比应在 **`15%–35%`** 之间（绝不能 > 50%）；
3. **严格因果无偷看**：任一轮释放的译文对应的源词 `xmax` 必须 `<=` 当前块右边界 `rbound`（无未来块泄漏）；
4. **文本干净度**：无未读说话人前缀（`盖茨：`）、无舞台括号 `(Laughter)`、无破损转义引号 `\"\"`、无中文字间多余 ASCII 空格。

#### (B) 若现成轨迹合格则直接转训练清单；若轨迹列有瑕疵则按以下标准重建
综合 **InfiniSST**（MFA + 单调包络 + 960ms 网格）、**HPO**（ASR/QE 双重质检过滤）与 **EASiST**（保真意群顺译）的优点：
1. **语料过滤**：直接复用 `comet_high_v3` / `nospeaker` 中清洗后的高 COMET 句对，并用 Whisper ASR WER（`≤ 0.20`）剔除声学–字幕错配句；
2. **正确的未对齐词单调包络（修复 `prepare_multiturn_sft.py:207`）**：
   - 用 `Awesome-Align (model_with_co)` 或 `SimAlign (LaBSE inter)` 获取词对齐，MFA 获取英文词 `xmax`；
   - 对已对齐目标词 $j$，令 $r_{\text{raw}}(j) = \max_{i \in \text{align}(j)} \text{xmax}(i)$；
   - **未对齐目标词后向绑定（绝不默认赋 `total_samples`）**：从右往左扫描，若目标词 $j$ 无对齐，令 $r_{\text{raw}}(j) = r_{\text{raw}}(j+1)$（随右侧最近一个已对齐实词一起打包释放；仅句尾末尾无对齐助词/标点随最后一个已对齐实词释放）；
   - 最后从左往右做单调前缀最大化：$r_{\text{mono}}(j) = \max(r_{\text{mono}}(j-1), r_{\text{raw}}(j))$，确保严格因果且不锁死句首；
   - *(可选进阶)*：若有本地强 LLM（如 Qwen3-32B），可对长倒装句做“保真意群切分对齐”（约束尽量保留原参考译文用词以保 BLEU，仅将 `src` 与 `tgt` 切成一一对应的单调意群块，再由 MFA 查每个 `src` 意群末词的 `xmax`）。
3. **固定 `960 ms` 切块 + SyncRollback 半截词顺延一致**：
   - 按 `15,360` 采样点（960 ms）推进块右边界 `rbound`；
   - 仅当 `r_mono(j) <= rbound` 时在第 $k$ 轮释放目标词 $j$；
   - 若切点 `rbound` 劈在某个英文词中间（`xmin < rbound < xmax`），不仅该词译文顺延到下一轮，还将该半截词起点 `[xmin, rbound)` 的音频尾帧顺延拼入第 $k+1$ 轮输入开头，使 SFT 训练分布与 SyncRollback 推理重听完全一致。

### 3. 训练与推理代码必改的 5 个具体位置
1. **末轮显式 `[END_OF_SPEECH]` 标记（训推严格一致）**：
   - 修改 `proposed_modules/backbone_simulsense.py:_streaming_user_audio_prompt_embeds(tgt_lang, is_final_turn: bool = False)`：当 `is_final_turn=True` 时，在 `<|audio_end|>` 后追加 `\n[END_OF_SPEECH]`；
   - 同步更新 `stage01/train_multiturn_sft.py:build_teacher_forced_input` 与 `stage01/run_stage1_streaming.py` 末轮调用。
2. **修复 `@torch.inference_mode()` 阻断 `speech_adapter` 梯度的隐藏坑**：
   - `proposed_modules/backbone_simulsense.py:354` 目前在整个 `encode_speech_with_raw_states` 上挂了 `@torch.inference_mode()`，导致输出的 `adapted` 是 inference tensor，解冻 `speech_adapter` 时无法反向传播！
   - **改法**：去掉函数头部的 `@torch.inference_mode()`，仅在 `self.speech_encoder(...)` 前向块上包 `with torch.no_grad():`，让 `self.speech_adapter(raw_slice)` 在训练期正常建图求导。
3. **解除 `train_multiturn_sft.py:37` 的 `16_000`（1s）死锁**：
   - 支持 `--chunk-samples 15360`（960 ms），并允许每轮读取显式 `(start_sample, end_sample)` 以兼容半截词留尾训练样本及 28.8s 多句长窗样本。
4. **恢复 Whisper 滚动左上下文默认配置**：
   - 训练与推理统一使用 `--whisper-left-context-ms 15000`（15s 滚动左窗，或 `-1` 最多 30s 左窗）+ `--whisper-do-normalize`，**严禁开启** `--whisper-padding-mask`，**严禁传 `0`**。
5. **解除 `train_multiturn_sft.py:189` 单机 8 卡与 1-epoch 短训死锁，支持 24×910B 长训练**：
   - 放开多节点 `WORLD_SIZE`（如 24 卡 / 32 卡，集群提交务必**排除坏节点 `review-npu-node`**）；
   - 增加 `--epochs`（2–3 epoch）、Cosine LR + 5% Warmup、每 0.5 epoch 保存一次 checkpoint；
   - 同时训练 **`speech_adapter` + `Qwen3 LoRA`**（保存时同时落盘 `speech_adapter.pt` 与 `adapter/` LoRA 权重，并在加载端配套读取）。

### 4. 两级门控训练执行流程（绝不单看 XCOMET）
> **评测避坑提醒**：`stage1_xcomet_xl_smoke_20261210_r1` 已证实 **空字符串 `""` 在 `XCOMET-XL` 下会拿到 `0.6705` 的假高分**！任何验收都必须把 **空输出数 = 0** 和 **长度比（Length Ratio ∈ [0.85, 1.15]）** 作为前置硬门槛。

1. **Gate A（4,096 条干净样本，8×910B，~20 分钟快速验活）**：
   - 在现有 `15 sanity + 20 holdout` 上跑多轮 `no_retain`；
   - **放行标准**：`空输出 = 0`、`6-gram 复读 ≤ 1 条/集`、`BLEU ≥ 20.0`（追平原生前缀 `20.62`）。
2. **Gate B（10 万条全量数据，24×910B，2–3 Epoch 长训练）**：
   - Gate A 一过立刻启动全量长训；
   - 对每 0.5 epoch 保存的 checkpoint 在 `dev` 上测 `BLEU + XCOMET + 空输出率 + CA-LAAL`，选出最优多轮对话底座权重，作为后续所有实验的冻结底座。

---

## 四、高质量跨模态对齐头选头与验收方案（1,500 条定稿版，待多轮 SFT 底座产出后执行）

### 1. 为什么旧版 `stage01/calibrate_heads.py` 不过关？
1. **伪金标（线性均匀切分）**：`calibrate_heads.py:116-140` 的 `build_monotonic_token_spans` 未使用任何跨语言词对齐，直接按 `i / T * S` 把语音均匀等分，选出的是“沿对角线机械滑动的位置头”而非“跨模态语义对齐头”（最高分仅 `0.358`）；
2. **未过滤虚词与标点**：对“的、了、在、逗号”等无声学对应的 token 一视同仁打分，严重稀释真对齐头信噪比；
3. **无 Audio Mass 门控**：直接在音频区间内部做重归一化（`in_span / tot`），未剔除 98% 注意力都在文本历史或分隔符上的纯文本头；
4. **单轮离线旧权重失配**：旧标定在零样本单轮整句上进行，未反映多轮 SFT 权重与 `<user><assistant>` 多轮交错 Raw-KV 结构。

### 2. 新版选头原则与 1,500 条数据构建
- **端到端靶心**：在 **多轮 SFT 后的权重 + 960 ms 多轮对话增量 Raw-KV 格式（含 15s 滚动左上下文）** 下运行；观测 Qwen3 各头 `(l, h)`（`36 × 32 = 1,152`）在 **Adapter 后语音向量 $e_t$** 上的原生 SDPA 注意力，金标直接锚定 **原始音频上的 MFA 真实词帧区间 `[xmin_f, xmax_f]`**（50 Hz）。
- **1,500 条严格隔离划分（按 `talk_id` 分组，与 `dev/tst-COMMON/ACL60` 零重叠）**：
  - 准入条件：时长 `4.0–15.0s`、Whisper ASR `WER ≤ 0.15`、中英长度比 `[0.9, 2.8]`、无说话人前缀/舞台括号/转义乱码、清除中文假空格、整句 MFA 覆盖率 `≥ 95%`；
  - **标定集（1,000 条）**：用于全头初筛、自由生成重排与滞后量 $\Delta$ 估计；
  - **留出验证集（500 条）**：严格不参与选头，并自动从中标记 **≥ 150 条非单调倒装压力子集**（句内存在真实声学帧与线性位置帧相差 `≥ 15 帧 / 300 ms` 的锚点）。

### 3. 高质量实词锚点（High-Quality Anchor）的 7 条硬规则
执行 `中文词 (jieba) ↔ Awesome-Align (model_with_co 双向交集) ↔ 英文词 ↔ MFA 帧区间 [xmin_f, xmax_f]`，一个锚点必须**同时满足**：
1. **严格 1-to-1 对齐**：双向交集中源词与目标词均为唯一单边连接；
2. **高对齐置信度**：后验对齐概率 $P_{\text{align}} \ge 0.70$；
3. **句内唯一性**：该英文词在源句仅出现 1 次，且该中文词在目标句也仅出现 1 次（消除同词多处出现的定位歧义）；
4. **实词过滤**：剔除标点、数字、中英停用词/虚词与口语弱锚点词（英文保留 `NOUN/PROPN/VERB/ADJ/ADV` 且长度 ≥ 3；中文剔除单字虚词，优先词长 ≥ 2）；
5. **有效声学跨度**：$4\text{ 帧 (80 ms)} \le \text{xmax}_f - \text{xmin}_f \le 75\text{ 帧 (1.5 s)}$；
6. **避开首尾 Sink**：距离整句音频起点与终点均 `≥ 5 帧 (100 ms)`；
7. **干净 BPE 边界**：经 Qwen3 `offset_mapping` 绑定的 BPE token 不跨词粘连，取**首 token $k_{\text{first}}$**（对应预测位 `k_first - 1`）为主观测点。

### 4. 两阶段选头（1,152 头 → Top-24 → Top-K）
1. **阶段 A（1,000 条 960ms 多轮 Teacher-Forcing 初筛 Top-24）**：
   - 提取全局因果 softmax 注意力 $A_{l,h}(i, t)$（屏蔽每块首尾各 1 帧 sink）；
   - **硬门控**：绝对音频注意力质量 $M_{l,h} = \mathbb{E}_i[\sum_{t \in \text{audio}} A_{l,h}(i, t)] \ge 0.05$（直接淘汰纯文本头）；
   - 按 $\text{Score}_{l,h} = 0.4 \cdot \text{Hit@}\pm 3_{\text{all}} + 0.3 \cdot \text{Hit@}\pm 3_{\text{non-mono}} + 0.3 \cdot \text{FocusRatio}$ 选出 **Top-24 候选头**，并记录各头中位滞后 $\Delta_{l,h} = \text{median}(t^* - t_{\text{mid}})$。
2. **阶段 B（300 条标定子集多轮真实自由生成 + 波形遮蔽因果终选 Top-K）**：
   - **自由生成回验**：让模型按 960ms 多轮贪心解码输出 `hyp`，用 `Awesome-Align` 对齐 `hyp ↔ src_text` 重算真实输出下的 $\text{Score}^{\text{free}}_{l,h}$；
   - **原始波形遮蔽因果检验**：将锚点对应的原始波形 `[xmin, xmax]` 置静音重跑，淘汰原区间注意力下降 `< 50%` 的纯位置偏置头；
   - 在 `K ∈ {4, 8, 12}` 中选定前沿误差最小的 **Top-K 头** 与系统滞后补偿 $\Delta_{\text{stream}}$，落盘 `top_heads_zh.json`。

### 5. 500 条留出集三关验收与止损线
在未见过的 500 条留出集（960ms 多轮自由生成）上与 **旧版线性头 / 随机 K 头 / 全头平均** 对照：
1. **反假位置头关**：倒装压力子集（≥150 条）非单调锚点 `Hit@±3 ≥ 55%`，且显著高于旧版线性头（+15pt 以上）；
2. **原始音频保位关**：扣除 $\Delta_{\text{stream}}$ 后词级定位误差 **`MAE ≤ 150 ms`（7.5 帧）**；
3. **当前块留尾闭环关**：当前 960ms 块已译覆盖前沿 **`MAE ≤ 200 ms`（10 帧）**，当前块末尾未译实词二分类检出 **`ROC-AUC ≥ 0.85`**，并人工抽检 20 条倒装样例逐词核验。
- **止损条款（No-Go）**：若多轮 SFT 底座上实测倒装 `Hit@±3 < 35%` 或未译检出 `AUC < 0.70`，直接判定该底座注意力不支持帧级前沿追踪，关闭 `Fast-DOA` 分支，仅以高可靠的 **`Probe-only` 选择性留尾** 推进主实验。

---

## 五、执行先后顺序总览（严禁倒置或盲目并发）

| 顺序 | 任务 | 资源与耗时 | 放行条件 / 产出 |
| :---: | :--- | :--- | :--- |
| **1** | 体检服务器现成两份 10 万条 960ms 数据；合格则转清单，不合格则按修复版单调包络重建 10 万条 `960ms` 轨迹 | CPU，10–40 分钟 | 零 `talk_id` 泄漏；非末轮空等待率 `15%–35%`；无脏字幕符号 |
| **2** | 修改 `backbone_simulsense.py`、`train_multiturn_sft.py`、`run_stage1_streaming.py` 5 处协议与长训限制 | 本地/CPU，单测通过 | 末轮 `[END_OF_SPEECH]` 生效；`speech_adapter` 可求导；15s 滚动左窗开启 |
| **3** | **Gate A**：4,096 条干净样本快速验活 → 测 `15 sanity + 20 holdout` 多轮 `no_retain` | 8×910B，~20 分钟 | `空输出 = 0`，`6-gram 复读 ≤ 1`，`BLEU ≥ 20` |
| **4** | **Gate B**：10 万条全量 960ms 多轮 SFT 长训练（2–3 epoch，`speech_adapter + LoRA`） | 24×910B（排除 `0022` 节点），数小时 | 产出 `dev` 最优的 `1× 压缩 + 多轮对话` 冻结底座 |
| **5** | 在新底座上运行 1,500 条多轮对齐头选头与三关留出集验收 | 1×910B，~25 分钟 | 通过三关则产出 `top_heads_zh.json`；未过止损线则锁定 `Probe-only` |
| **6** | 运行 Stage 1 En→Zh 同预算对比（`no_retain` / `repeated_input` / `fixed_holdback` / `Probe-only` / `[可选] Probe+FastDOA`） | 8–24×910B | 汇报实际重听旧帧预算、首次不可撤回错译率、`BLEU`、`XCOMET`、`CA-LAAL` |

> **当前明确不做的事**：在步骤 4 的多轮 SFT 底座产出之前，不再做零样本 Prompt 微调、不再扫 LoRA alpha 插值、不提前标定对齐头、不提前跑 Stage 1 多臂测评或 Stage 2 GRPO。

# G2-A 开训前复核 · 英中

**PR14 中断封存。下文仅为旧版本记录，禁止按旧步骤执行。** 当前仅可使用[无状态合成演练](STATELESS.md)，双臂运行变更见[实测清单](PAIRED_LAUNCH.md)。

**HOLD。工程门控已补，独立源窗核准仍缺。** 最新 [双路发包和运行核验](NATIVE_INTAKE.md) 对本页旧方案作补充。继承 748c783 的[预注册 v1](PREREGISTRATION.md)，未改动其字节或阈值。未启动训练、短跑、NPU、旧结果复测或模型评估。未访问三套封存材料，未用开发集或安全集选步。英德没有本轮实验。

## 21 个安全 talk 的证据

[收据](PAIRED_RECEIPTS.json) 给出原清单、源窗与命题草案、听写包和保管记录的 SHA-256。只对 A 的固定清单做源侧处理。对照原始 WAV，核对单声道 16 kHz PCM16、起止样点、前后各至多两秒邻窗中的对应区间、每 15,360 样点的连续分块及末轮。逐题读取既有源文及中文参考用于制定各一条必要命题，固定触发词、线索、完整义项及原文依据。执行者接触了全文，不能充当未曝光的听者。未读模型译文、声学模型预测或自动对齐结果，未用 ASR 补词。

|项目|当前证据|
|---|---|
|原始 PCM、末轮样点和标记|21/21 一致，共 2,658,720 样点、166.17 秒、186 轮。清单全部 natural_end=true|
|语音内容与原切窗是否吻合|待听审。样点吻合不能排除原语料取窗偏移、跨句串音或必要词被切掉|
|必要命题|21 条各一项，已按原字节锁定草案，未获独立批准，未回填最早完整可说轮|
|有效分母|已核准 0，待核 21，已判无效 0。当前无法确认 ≥18，不得开训|

保管者在受控环境可执行以下复算。两个位置参数分别指向旧 A 清单及新锁存的 source.lock.json。原始清单、语音、命题、映射与听者材料均不公开。

```bash
python3 -B -m stage01.check_safety_source "$A_MANIFEST" "$SOURCE_LOCK"
```

原 1a、配套映射和二次包装已撤回隔离，旧散列只供追溯。A_safety 按本轮授权使用两个独立全新隔离多模态进程原生音频盲听。两位已接触旧映射的协调员只负责隔离、传递与锁存。保存实际 model、model_version、process_id、listener 和 issue_nonce，验证 unseen_full_text、unseen_outputs、independent、direct_audio_input 均为布尔真。没有人耳投票。同底层模型可能有共同偏差，合成音频通路测试不代表截断音节识别准确率。逐阶段执行和双路回传见[核读工具](NATIVE_INTAKE.md)。未知项留在原集合，不替换。

## 进程内等待与止损

两个独立的 8-rank 作业各持有自己的模型、优化器、随机流和迭代器。后续只有获准时才可各按 8 卡、160 CPU、960 GB 申请。训练入口对正式 fixed0、fixed18 强制要求共享的全新 --paired-dir、外部锁定的 --launch-sha 和原 --step0。两个输出目录分别固定为共享根下的 fixed0、fixed18。缺任一准入文件均不能进入真实训练。安全监测使用两臂同一组 R18 推理设置，包含 960 ms、贪心、上限 48、关闭外部截断。

1. 进入正式循环前，两个作业都验证共同封存的审批摘要、21 项来源、独立核准分母、书面放行、共同零步安全基线的逐轮和逐题收据。每臂 rank 0 重验原始 PCM。只在独立源侧签收后才允许形成零步监测基线。
2. 保存第 64、128、250 步权重并完成本臂同步后，所有 rank 均停在循环内。两臂各自 rank 0 写出含本步检查点散列、随机数、批次启动凭据和前序决定的到达收据。等待期间每 15 秒在各自作业内用短 HCCL 归约和 TCPStore 写入维持活动，不取得下一个训练样本。
3. 外部评测者对两份本步检查点完成同一批 21 项的核评后，受信保管者发布决定。每个 rank 复核两臂、共同初值、原始评测轨迹和评分，独立重算止损。语义判断由外部核评提供，程序不自行判译文。两臂 rank 0 还复算两份检查点各权重文件。没有明确 PASS 时继续等待或报错，任何越线均拒绝 PASS。
4. 每个 rank 写自己的决定散列确认。须收齐同一个决定的 16 份确认，再次校验决定及证据，本臂同步后才能继续。没有超时默认通过。单臂缺失、显式异常、心跳过期或等待超时均不放行。联停有传播延迟，保留现场。等待占用两个作业的资源，外部评测需要独立资源。若作业被平台终止，本实现无退出恢复功能，不得把仅含权重的快照当作连续训练重启。

对 A0−共同初值、A18−共同初值、同轮 A18−A0 三个方向分别计算净新增题数。四个语义安全事件只在同一已核准子集统计。无据承诺、终态错漏、首次完整正确在末轮、进入 a 时未完成且 a 与 a+1 均无正文并满足 a+1<L，任一增加 ≥4 题即停。整段零正文增加 ≥2 题即停。任一臂长度耗尽 ≥2 题即停，一题多次耗尽仍计一题。正文少于 48 个 token 方可记 eos。恰好 48 个且未遇 EOS，非末轮须为 max_tokens，自然末轮须为 end_of_stream，均计 cap。其他组合拒绝。后两项为机械事件，按全部 21 条检查，含源义未知题。正文按 accepted_text 去首尾空白后非空计算。仅 EOS 停止本身不构成空停。

## 受控输入约定

使用 UTF-8 JSON，全部散列均对原文件字节计算。示例构造与反例见 tests/test_paired_safety.py。对审批收据采用保管者受控写权限和外部留存散列。代码校验字节、关联和必填声明，不能证明人的身份或听音可信度。通过 paired_safety.publish 以同盘硬链接一次性发布，不覆盖旧记录。训练进程不签发评审决定。

|位置|所需内容|
|---|---|
|共享根|A_safety.jsonl、source.lock.json，两份散列在 check_safety_source.py 固定|
|listener_0.json、listener_1.json|source、listener、独立听者各自的存证链摘要 chain、四项声明及 cases。每个有效题要求双方 window_ok、endpoint_ok、target_ok 均为真且 anchor 一致。原件及链条另由保管者核验|
|approval.json|source、blind、listeners 两份文件摘要和 21 个 cases。valid 项给出 0 起算的 anchor，unknown 项给出 reason。未达成一致时保留未知，未实现第三人自动仲裁|
|launch.json|run_id 为新生成的 64 位十六进制标识，decision 为 ALLOW_G2_A，reviewer 记录授权方，approval、baseline 分别绑定批准文件和零步报告|
|baseline.json 及 gate_步数 下的 fixed0.json、fixed18.json|approval、manifest、arm、step、checkpoint、policy、trajectory_sha 和 cases。基线 arm 为 base，step 为 0。每题给出 natural_end、逐轮布尔数组 body 和 cap。有效题另需 early、wrong 和 first_complete（未完成为 null）。人工判断与模型盲码映射先分别锁定|
|对应同名 .turns|按原清单与轮次升序保存的原始逐轮 JSONL。复核 ID、轮数、音频截止、末轮提示、策略、重送、截断、停止原因、草稿提交、正文和耗尽标志|
|gate_步数/decision.json|decision 为 PASS、reviewer、step、launch、previous、baseline、ready 和 scores。后两者按 fixed0 和 fixed18 索引对应 .ready 与报告的散列。首次 previous 用启动摘要，随后用上次批准决定的摘要|

## 冻结和异常保护

正式 paired 与 smoke 均在每次优化器调用前后核对冻结参数的对象身份、requires_grad、梯度为空及 PyTorch 版本号。覆盖常规优化器更新与原地写入，不能检测绕过版本计数的底层存储写入。第 2 步继续区分 adapter、lora_A、lora_B。若任一组连续两步无非零梯度或连续两步无参数变化，先写完整分组账本并 flush 和 fsync，各 rank 用 MAX 同步停止信号后抛错，不允许进入第 3 步。个别零梯度不触发该规则。

## CPU 模拟

在 Linux aarch64 离线镜像使用 torch 2.6.0 CPU，关闭第三方 pytest 插件及设备自动加载。用 16 个线程模拟两个作业的文件交接，用计数器替换 AdamW 并驱动正式循环，覆盖第 2 步落盘停机、第 3 步冻结参数异常、64 和 250 步阻断。没有执行真实优化、训练恢复或设备同步。CPU 模拟不验证 HCCL 长时间空闲、跨节点共享盘一致性或实际评测质量。全量回归结果在收据中，未重测 macOS。

```bash
python3 -m pytest -q tests/test_paired_safety.py
python3 -m pytest -q tests/
```

# 在线覆盖状态接口与 D_dev 候选

## 实现范围

三个策略入口已加入 Stage 1 runner。semantic_only 只使用语义关联尾部。sync_holdback_no_trunc 加上 C2 半词保底。sync_rollback_full 在草稿生成后应用安全截断。最终轮对三个策略统一 R=0。

FastDOA 对每个产生的 n 个正文 token 要求恰好 n+1 个 Q/K 行，首行仅用于首步预测，正文 Readback 使用 steps[1:n+1]。缺行会标记 observer_abstain 并使用不截断的安全路径。每一行的音频概率都先由包含所有可见键的 softmax 得出，之后才抽取音频列。DraftTurnOutput 附带 Prefill 首步 stop 概率、采样温度、逐头 Readback 和源帧映射。

Raw-KV 音频 span 记录源 50 Hz 帧区间、提交轮次和重编码版本。可选历史裁剪后保留这些元数据。覆盖状态分别维护临时 draft evidence、只从 accepted_prefix 更新的 committed association、永久文本 token 状态、在线语义 UNKNOWN 和离散 COVERED/UNCOVERED/UNKNOWN/OPEN_TAIL。跨轮分数使用预登记的软并集、重编码衰减及连续尾部回退。

## 准入状态

阶段二接口单测和完整 CPU 测试通过。未在 910B 上执行新策略。首步停止概率和映射在 tiny Qwen 端到端测试中核验，CPU 测试不能替代设备实测。

40 条、40 个不同 talk 的候选清单通过了逐 talk 零交集审计。短窗和第二版微调集、C2 训练/标定/锁定开发集、旧 35、128 talk、旧声学 60、1,541 混合选头、旧 AlignAtt 20、pilot_200 及 confirm50 保护并集均为零重叠。confirm50 保持封存，候选清单只读锁定的训练排除并集和哈希，没有读取 confirm50 manifest。

两位标注者的表单各含 40 条源句、参考译文、MFA 词界和所有 960 ms 切点，不含策略输出或评分键。表单和 40 段音频保存在受控区。当前人工回填为 0/80，D_dev 还不是冻结评测集。参数仍是校准候选，frozen_protocol.json 尚未生成。

不得据此提交阶段三作业。Stage 3 需要先完成双语标签与分组、锁定参数和配额种子，并生成 frozen_protocol SHA。

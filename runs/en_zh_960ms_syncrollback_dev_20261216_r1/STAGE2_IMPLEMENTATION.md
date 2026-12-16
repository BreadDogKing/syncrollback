# 在线覆盖状态接口与 D_dev 候选

## 实现范围

三个策略入口已加入 Stage 1 runner。semantic_only 只使用语义关联尾部。sync_holdback_no_trunc 加上 C2 半词保底。sync_rollback_full 在草稿生成后应用安全截断。最终轮对三个策略统一 R=0。

FastDOA 对每个产生的 n 个正文 token 要求恰好 n+1 个 Q/K 行，首行仅用于首步预测，正文 Readback 使用 steps[1:n+1]。缺行会标记 observer_abstain 并使用不截断的安全路径。每一行的音频概率都先由包含所有可见键的 softmax 得出，之后才抽取音频列。DraftTurnOutput 附带 Prefill 首步 stop 概率、采样温度、逐头 Readback 和源帧映射。

Raw-KV 音频 span 记录源 50 Hz 帧区间、提交轮次和重编码版本。可选历史裁剪后保留这些元数据。覆盖状态分别维护临时 draft evidence、只从 accepted_prefix 更新的 committed association、永久文本 token 状态、在线语义 UNKNOWN 和离散 COVERED/UNCOVERED/UNKNOWN/OPEN_TAIL。跨轮分数使用预登记的软并集、重编码衰减及连续尾部回退。

## 准入状态

阶段二接口单测和完整 CPU 测试通过。完整臂在 910B3 上完成 3 条、19 轮技术核验，见[设备收据](GATE1_AND_910B_SMOKE.md)。首步停止概率和映射在 tiny Qwen 端到端测试中核验，CPU 测试不能替代设备实测。

40 条、40 个不同 talk 的候选清单通过了逐 talk 零交集审计。短窗和第二版微调集、C2 训练/标定/锁定开发集、旧 35、128 talk、旧声学 60、1,541 混合选头、旧 AlignAtt 20、pilot_200 及 confirm50 保护并集均为零重叠。confirm50 保持封存，候选清单只读锁定的训练排除并集和哈希，没有读取 confirm50 manifest。

两位标注者的表单各含 40 条源句、参考译文、MFA 词界和所有 960 ms 切点，不含策略输出或评分键。表单和 40 段音频保存在受控区。原 40 场回填已收到。两条音频窗错位，已隔离。其余 38 条标签待仲裁，每位审读者还需补标两条替换样本。D_dev 还不是冻结评测集，frozen_protocol.json 尚未生成。

不得据此提交阶段三作业。Stage 3 需要先完成双语标签与分组、锁定参数和配额种子，并生成 frozen_protocol SHA。

## 联合复核修订

主路径采用 Legacy-K8、E0 和预登记分段。历史与当前声学轨迹按源帧拼接，重编码按相交区间衰减一次。重投影仅使用历史接受词片的原始归一化分布。当前轮词片可以补译仍可见的历史词段。长段跨中点证据保留至以后各轮。短静音包含在连续尾部，30 帧分句停顿冲刷。E1 需单一连续活动段至少 8 帧且有可信峰，E2 另需标定的犹豫阈值。

完整臂先检查未提交的连续后缀。音频质量、头间 MAD、段内份额和峰位过门后，半词直接拦截，闭合近尾词还要求聚合单元最低生成概率低于安全阈值。高风险段无 anticipation 放行。仅被接受的词片可贡献持久覆盖。E0 的空轮指模型无草稿。草稿全截断仍可重听。

[五轮合成收据](../../tests/synthetic_coverage_receipts.json)中前三轮分别保留 9、8、35 帧。第三轮有草稿而被全截，第四轮首步 EOS，均为空提交。最后一轮强制清零。单测通过真实 runner 和序列化回放两条入口逐轮比较完整状态、置信度、预算及前缀。受控原档另在不截断联合臂复核 120/120 轮和 13,248 个可见前缀帧位置，分段、历史缺口、置信度、预算及接受前缀零差异。旧档无生成概率，未用来验证不确定性截断。

公开 CPU 测试见 tests/test_semantic_coverage_sync.py、tests/test_stage01_pipeline_e2e.py 及 tests/test_ddev_review.py。受控复算按顺序执行 coverage_replay.py --coordinate-only、coverage_replay.py、verify_state_parity.py、prepare_public.py 和 verify_archive_summary.py。旧 r2 的 L1 已撤回。设备与人工准入另行记录。

# 第 64 步错漏复核

2026-12-29，En→Zh。[原始 STOP 决定](G2_A_STEP64.md)保留。复用初值和两臂的 R18 轨迹、原始裁决及前 64 步账本。本次新增 CPU 核验和非盲语义复看。未重新推理、训练、选步或使用封存集。无 En→De 结果。

**A18 相对 A0 多错的三题中，只有一题在目标首次有充分依据的那一轮单独停笔。** 另一题两臂等待相同，末轮只有 A0 补回必要动作。还有一题两臂当轮都有正文，A18 漏掉了必要的频率限定。只检查空轮会漏掉后两种情况。

## 逐轮证据

每组 21 条、186 轮。18 个有效目标按锁定的首次支持轮对齐，3 个未知只纳入机械统计。空轮按贪心解码首个 token 即结束计，三组均与无提交正文一致。全部 558 轮逐 token 核对草稿与提交相同，外部截断为零。实际接收旧帧均为首轮 0、此后 18，末轮排空。停止概率为首个生成位置的结束符概率和，贪心选择无需超过 0.5。

|计数|初值|A0|A18|
|---|---:|---:|---:|
|非末轮空 / 165|0|32|54|
|末轮空 / 21|0|7|11|
|首次支持轮空 / 18|0|3|6|
|预注册连续两轮空停 / 18|0|1|1|
|终态错漏 / 18|6|7|10|

A18 对初值新增的 6 题中，5 题首次支持轮空且后续未补齐，另 1 题有输出。A0 新增 3 题中，1 题空，另 2 题分别发生后文矛盾、数量与单位误配。两臂各修复 2 题。两轮空停还要求下一轮严格早于末轮。末轮空也可能早已译完，两臂各有 5 个有效目标末轮空且终态正确。

把 A0 和 A18 在同一录音同一轮的输出配对。A0 有正文而 A18 空共 29 轮，反向 3 轮。限制到进入该轮前逐轮提交 token 完全一致的 79 轮，包括首次分歧轮，两个方向为 4 和 0。剩余 107 轮的历史已经不同，贡献了 26 轮净差中的 22 轮。首轮 21 对空与否全部相同。历史相同只指可见提交，模型权重与内部状态仍不同。该子集由输出决定，轮间相关，无法将差额归因为历史传播或固定配额的独立效应。

## 判读与敏感性

Codex 执行者已见源文、前缀 ASR、原票和臂身份，按全部累计提交检查必要成分，未听音、未做独立盲评。保留原判。

- 年份与事件的关系在三组中分别遇到时间矛盾、数字重复拼接、日期可直接修饰后件。第三种读法有歧义，不能确立前一事件的发生年份。
- 频率在初值的前文有明确表述，后续展开结局。A0 直接限定结局，A18 只列出可能性。列举多个结果无法表达其中一个很常见。
- 数量题的初值依赖跨句推断说话者的经历，证据较弱。若收紧这一处，或不接受初值前置的频率限定，单改任一项均使初值从 6 变为 7。放宽上述年份或频率题中 A18 的任一项则让 A18 从 10 变为 9。各情形下净增均为 3，其他终点保持原值时均无触发项。此为事后敏感性，未重签裁决。

## 两臂的训练监督

按 [训练入口](stage01/train_sft_v2.py) 的 16 份账本核对每臂 2,048 个相同样本。核对两个固定计划、PCM 散列、账本 token 数和逐轮标签。用本地分词器文件、模板及占位声学张量在 CPU 调用原版 `parse_turns`、`encode_turns`、[`build_tree`](stage01/retain_sft.py)。逐轮核对预测位置、首末监督位置的可见键与逻辑位置。两臂标签完全一致，模拟未覆盖声学特征值、实机注意力内核或梯度。

每臂 42,169 轮中空文本 8,182 轮（19.40%）。每轮一个 EOS，空轮只预测 EOS。提交副本不再计算损失。159,865 个标签中空轮 EOS 占 5.12%，按每条样本内部先平均、再等权平均为 5.76%，该比例不代表梯度贡献。非末空轮 8,070 个，其中 7,932 个后续有正文，不能从空目标推断目标内容已被删除。

自然结束的 582 个训练样本末轮空标签 19 个。按末轮新增音频是否超过 18 帧对应的 360 ms 分层，短尾 16/179、长尾 3/403。安全监测的短尾空输出为 A0 6/10、A18 7/10，长尾为 1/11、4/11。训练参考与监测生成来自不同样本和历史，仅作描述。无证据将漏译单独归因于空文本监督，亦未发现重复监督或提交截断。

## 复核方法与问题

请集中评估跨句推断是否足以满足同一必要关系标准，以及后续是否应在非安全开发集分开验证首次等待和延迟后的补译。原始逐题资料仅在受控环境。公开[汇总](G2_A_STEP64_DIAGNOSIS.json)可在仓库根目录复算计数关系。

```bash
python3 -B - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path('.')
d = json.loads((root/'G2_A_STEP64_DIAGNOSIS.json').read_text())
raw = (root/'G2_A_STEP64.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == d['parent_summary_sha256']
prior = json.loads(raw)
for arm, row in d['arms'].items():
    assert row['all']['n'] == row['nonfinal']['n'] + row['last']['n'] == 186
    assert row['all']['empty'] == row['nonfinal']['empty'] + row['last']['empty']
    assert row['anchor']['n'] == prior['semantic_n']
    assert row['stall'] == prior['totals'][arm]['stall']
    if arm != 'base':
        assert row['regressed_empty'] + row['regressed_body'] == prior['paired_wrong'][arm+'-base']['new_wrong']
for key, result in d['pairing'].items():
    counts = result['empty_pattern']  # A0 then A18, E empty, T text
    assert sum(counts.values()) == result['n']
    net = counts.get('TE', 0) - counts.get('ET', 0)
    assert net == {'all': 26, 'same_prefix': 4, 'initial': 0}[key]
t = d['training']['counts']
assert t['turns'] == t['eos'] == t['nonfinal'] + t['rows']
assert t['empty'] == t['nonfinal_empty'] + t['natural_final_empty'] + t['cropped_final_empty']
print('OK')
PY
```

# 评审汇总

以已合入声学优化的 main 为基底，合并旧评审分支的最终版本。此提交同时保留已完成的实验及其先验、复用和验证边界。不同阶段的报告用于各自的数据、权重和推理版本。后续报告中的修订优先用于其明确覆盖的旧结论。

## 开始阅读

- [阶段证据索引](REVIEW_GUIDE.md) 汇总三线实验、AlignAtt 选头和阶段性裁决。
- [自适应声学回看](ADAPTIVE_ACOUSTIC.md) 记录已合入的 C2 优化路线。后续声学回看默认采用冻结 C2 和 balanced。
- [40 条空轮整段暂存测评](runs/en_zh_defer40_20261228_r1/RESULTS.md)、[两轮恢复诊断](runs/en_zh_wait40_20261228_r1/RESULTS.md) 和 [本轮等待修订](runs/en_zh_wait_revision_20261228/RESULTS.md) 分开记录。请重点核对跨轮误译、输出时间间隔与实际旧帧重送。
- [词义暂缓提交的零训练诊断](COMMIT_GATE_ONE.md) 保留为研究记录。在线流程没有增加提交判断头。
- [PR 15 五个探针事实与证据索引](NPU_ZERO_UPDATE_PROBE_RESULTS.md)、[G2-A 运行前绑定](ONE_PASS_CLOSEOUT.md) 仅供复核。G2-A 继续 HOLD，此提交不签发 ALLOW_G2_A。冻结 0/18 帧配额与 R18 安全监测不变。

## 原评审来源

下列是本次汇总的来源。已存在的仓外反馈仍归原 PR 追溯。PR 17 已合入 main。

| 来源 | 最终提交 | 本次保留边界 |
|---|---|---|
| [#1](https://github.com/BreadDogKing/syncrollback/pull/1) | 3064b2a6 | 汇总后关闭旧入口 |
| [#2](https://github.com/BreadDogKing/syncrollback/pull/2) | 4aba20d4 | 汇总后关闭旧入口 |
| [#3](https://github.com/BreadDogKing/syncrollback/pull/3) | 21cd5e5f | 汇总后关闭旧入口 |
| [#4](https://github.com/BreadDogKing/syncrollback/pull/4) | 8b5aa223 | 汇总后关闭旧入口 |
| [#5](https://github.com/BreadDogKing/syncrollback/pull/5) | a31dd12f | 已有仓外反馈或相关回执，保留原入口 |
| [#6](https://github.com/BreadDogKing/syncrollback/pull/6) | dfdf43cc | 已有仓外反馈或相关回执，保留原入口 |
| [#7](https://github.com/BreadDogKing/syncrollback/pull/7) | 36aa24c0 | 已有仓外反馈或相关回执，保留原入口 |
| [#8](https://github.com/BreadDogKing/syncrollback/pull/8) | d65062c4 | 已有仓外反馈或相关回执，保留原入口 |
| [#9](https://github.com/BreadDogKing/syncrollback/pull/9) | 2d5c26b5 | 汇总后关闭旧入口 |
| [#10](https://github.com/BreadDogKing/syncrollback/pull/10) | 8e9ebfab | 已有仓外反馈或相关回执，保留原入口 |
| [#11](https://github.com/BreadDogKing/syncrollback/pull/11) | 44bcff26 | 汇总后关闭旧入口 |
| [#12](https://github.com/BreadDogKing/syncrollback/pull/12) | 748c783d | 汇总后关闭旧入口 |
| [#13](https://github.com/BreadDogKing/syncrollback/pull/13) | 5a2cc4e3 | 汇总后关闭旧入口 |
| [#14](https://github.com/BreadDogKing/syncrollback/pull/14) | 34d175d0 | 已有仓外反馈或相关回执，保留原入口 |
| [#15](https://github.com/BreadDogKing/syncrollback/pull/15) | 8b12cb88 | 已有仓外反馈或相关回执，保留原入口 |
| [#16](https://github.com/BreadDogKing/syncrollback/pull/16) | 3bfce16f | 汇总后关闭旧入口 |
| [#18](https://github.com/BreadDogKing/syncrollback/pull/18) | 1fd4b045 | 汇总后关闭旧入口 |
| [#19](https://github.com/BreadDogKing/syncrollback/pull/19) | 5094c6b3 | 汇总后关闭旧入口 |
| [#20](https://github.com/BreadDogKing/syncrollback/pull/20) | 5114d08c | 汇总后关闭旧入口 |
| [#21](https://github.com/BreadDogKing/syncrollback/pull/21) | 1fbf10c7 | 汇总后关闭旧入口 |

## 请评审判断的问题

1. 请核对保守恢复触发是否仍在低把握处提前提交，把空轮减少、词义正确和模型重复分别判断。
2. 请核对空轮整块暂存时源样点、KV 写入、末轮排空和实际回看成本。固定组预算是普通留尾提案，空轮可能覆盖它。
3. 旧探针和 G2-A 账本只请补查会影响复现、安全或训练授权的实质缺口。保留已经确认的事实，不重复要求跑五个探针。

请一次反馈阻断问题与可后续改进项，附文件位置、依据和不确定性。可使用代码、脚本、模型或既有证据。未运行、未听音或复用时如实注明。无须增加评审形式。

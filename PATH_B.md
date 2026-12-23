# PR15 增量 · 路径 B 与双节点白名单

**G2-A 继续 HOLD。** 项目所有者已批准计量路径，裁定旧链存证后永久封存作废，并原则批准补丁复核后的五个探针。工程增量、签发摘要和核验边界见 [收据](PATH_B_RECEIPTS.json)。本次未调用真实 agy，未开封真实回传，未提交 NPU、基线或训练，未访问三个封存来源。合成结果不得作为实际有效题数。

## 一次交接

- 两位评审员各取一份新的路径 B 合成包，分别校验 SHA-256。不要用此前的未启动包。双方新建独立目录、同步目录及日志目录，只同步最终 .seal。每路使用自己的真实模型声明。主协调端不参与判断。按包内 README.txt 操作。
- 保管方另取旧链只读核验工具。原来两条 08 散列按评审方报告列示。当前工作区只有原签发材料，已复算两条起始链接和 18 个预期 box 的摘要。没有真实 18 份 .seal，故没有已验签收据。不能用两条链头替代原签名验收。核验器已在合成签名链验证，使用原始 RELAY 副本后才产生真实 archive.json。
- 乙线在双方快速复核通过后限白名单执行。无需等待真实源侧判义。授权不包含训练。甲线必须通过路径 B 两路完整平台演练、旧链存证和补丁复核，才能受控签发全新正式包。两线并行，最后按 [集中执行单](ONE_PASS_CLOSEOUT.md) 统一收口。

## 合成演练

协调端 Python 3.10+、cryptography，调用本机已获准的 agy。解开外层包，再把 synthetic.zip 解至 package。复制并填写 declaration.template.json 为 declaration.json。两条命令分别在独立协调服务及桥接终端运行，RELAY 为本次专用路径。

```bash
python3 -B -m stage01.native_drill supervise package work RELAY declaration.json logs
python3 -B -m stage01.agy_bridge work attempts --agy agy --timeout 480 --total 28800
```

每批重新启动 agy acp --stdio，独立空 cwd 及 --gemini-dir，关闭默认定制。协商 ACP v1 原生音频能力，要求模型 ID 与配置一致。模型版本按协调者锁定声明保存，无法独立从后端证明。只接收当前会话的文本回答。禁用工具、MCP 和历史上下文。只接受严格 JSON 数组。每批实际写入的 session/prompt UTF-8 整帧含换行，发送前计量，原始请求 ≤ 整帧 ≤ 20 MiB。其余初始化帧不属于此数。后端 HTTP 不可见，其大小不作推断。

agy.log 保留在每个调用的独立受控目录，桥接扫描完整日志拒绝 mediaresolve 和 errorreport.go，记录原日志散列、Trace 和 ResponseID 的摘录、usage、帧散列和长度。收集端再解析签名绑定的日志摘录和明确错误状态，核实 usage、帧长度、调用及响应 ID 唯一性。没有原始日志时，收集端无法独立重扫协调端全部日志。非空 usage 是 agy 扩展要求，不能从通用 ACP 的 used/size 猜测。若 agy 实际能力、模型选择、日志格式或 usage 字段不兼容，保留失败记录，不能人工补数。

提交前与收集端都按原批区间核对 uid 和字段。任何未锁批在原死线内可纠正，已锁记录不改，超时不续接。每路最终只向保管方交合成 return.zip、RETURN 散列、最后 LOCKED 和退出记录。禁止外发含敏感信息的原始日志。合成收集入口为 `python3 -B -m stage01.native_intake collect DRILL LEFT RIGHT OUT --pin DRILL_PIN`，只产生 drill_only.json。收集后的新签发必须从空目录生成全新 nonce、私钥和随机题序。

## 旧链只读存证与重发

保管方工具内仅含代码、旧签发公钥登记摘要和本次只读授权记录。使用固定的登记表与 18 个未改名 .seal，输出目录独立于旧现场。

```bash
python3 -B -m stage01.native_audit legacy.authorization.json legacy.roster.json RELAY_COPY archive.json --pin 684cf09467a6accc2f5070f92433e596083e603c451f1730f47f23380065c203
```

默认检查签名覆盖的 answer_sha 格式与完整性，不读取听判答案。若保管方可在本地提供两路只读 locked 副本，加 --answers LEFT_LOCKED RIGHT_LOCKED 仅重算答案文件字节散列。回执 raw_answers_rehashed 披露核验范围。未提供原始 .seal 时不得写 VERIFIED_REVOKED。旧批无迁移、恢复或补签功能。

重新签发入口为 `python3 -B -m stage01.native_intake issue MANIFEST SOURCE_LOCK NEW_DIR AUTH ARCHIVE DRILL_RESULT --pin AUTH_SHA`。保管方 AUTH 须指定 action 为 REISSUE_STATELESS_NATIVE_V2、custodian、reviewed 和 platform_pass 均为真、source、rule、archive_sha256 和 drill_sha256。仅受信保管方持有并在外部固定授权摘要。脚本首先验证批准、存证双链头与数量、平台双路 29 阶段收据及规则，随后才允许读取正式源窗。SHA-256 校验文件关联，外部授权和真实听判性质由保管方负责。正式收集拒绝 simulator、mock、dummy、test 等保留名称。正式批准仍须至少 18 项，执行 [早轮规则](ANCHOR_LOCK.md)。

## 乙线五场景

64 位十六进制标识已冻结于 [probe_ids.json](scripts/probe_ids.json)。标识只用于匹配，不是放行凭据。每次启动须指定对应 AUTHORIZED_PROBE_ID、单独新目录及同一行的显式参数。五个作业墙钟预算合计 15,600 秒，即 4 小时 20 分，按 16 卡连续占满上限约 69.33 NPU·小时，不含排队。不得将此估算当作实测。

|INJECT|SECONDS_TO_TEST|JOB_WALL_SECONDS|注入和验收|
|---|---:|---:|---|
|none|6900|9000|长时轮询和恢复归约|
|rank|30|1500|fixed0 的 rank 3 抛出本地异常，观察共识后清退|
|abort|30|1500|同一 rank 写 ABORT，观察双臂联停|
|slow|30|1800|同一 rank 额外等待 45 秒，检查恢复|
|hard_exit|30|1800|受害 rank 留下注入凭证后立即退出 73，不由该 rank 写 ABORT；其他 rank 可在收到 SIGTERM 后写入|

首次达到指定秒数的轮询发起注入，时间可能晚于标称秒数。记录每 rank 的轮询、注入和退出时刻，分别查节点配置和设备版本。真实 SIGKILL、驱动阻塞或掉电无法保证 Python 写出最终记录。外部调度状态必须一起核证。探针入口不导入模型栈。调度配置见 [运行清单](PAIRED_LAUNCH.md)。站点模板、NPU 资源键及准入策略仍需在放行后由站点服务端 dry-run 确认。未擅自创建作业。

## 本次定向证据

只运行 tests/test_pathb.py、tests/test_probe_guards.py、旧链只读合成验签、双路合成回传收集与生产循环计数器模拟的相关用例。离线 Linux CPU 共 44 项通过。桥接测试使用本地独立模拟 ACP stdio 子进程。首次合成旧链测试的文件名与新版 64 位 nonce 不匹配，修正测试夹具后通过。两个 bash 入口通过语法检查，五个场景用模拟调度命令渲染。PR15 前版 407 项和评审员 78 项验收结果沿用，未重跑旧全量。未在 macOS 或真实 agy 1.5.31 上复测。

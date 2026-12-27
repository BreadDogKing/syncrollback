# G2-A 双臂启动与实测清单

[当前收口单](ONE_PASS_CLOSEOUT.md)列出源侧、共同初值和授权状态。[五场景实测](NPU_ZERO_UPDATE_PROBE_RESULTS.md)通过站点 VC 网关执行。直接创建 Volcano Job 的模板仅离线渲染过，不能据模板声称 VC 实际采用某项控制器策略。

## 正式提交

- 在独立、干净、带 Git 元数据的检出中调用 `bash scripts/submit_paired.sh train ROOT LAUNCH_SHA ENV_FILE`。ROOT 在检出外，配置文件设 `PAIRED_BACKEND=vc`、PARTITION、IMAGE、CONTROL、PLAN_DIR、STEP_ZERO、WHISPER、QWEN、SIMULSENSE、PYTHONPATH 及三项时限。配置中不放凭据。保留原有直接 Volcano 接口供有权限的站点使用。
- 两任务同驻，`-n 2 -mt 2 -g 8 -c 160 -m 960g`，合计 16 NPU、320 CPU、1,920 GiB。站点外层 RANK 0/1 选择 fixed0/fixed18。节点入口先检查 VC_TASK_INDEX、VOLCANO_TASK_INDEX，再查 RANK，经映射后清空外层进程组变量。各自使用本地 torchrun、TCPStore 和独立 8-rank HCCL 组，跨节点只共享文件。
- 提交前核对书面决定、独立运行目录、代码提交、环境散列、两份锁、基线轨迹、固定步数和监测点，按实际代码复算源侧及基线。节点复核输入清单、HEAD、授权和三项时限。VC 命令、提交回执和 vc info 留在受控目录。torchrun 禁止重启，外层 timeout 在时限后发送 TERM，最多另等 90 秒强制退出。VC 网关不暴露模板的全部重试、调度及超时字段。调度终态必须另查，异常保留现场，无自动续跑。
- 监测点使用单独的单卡推理进程。两份 ready 到达后按臂调用 `python3 -B -m stage01.safety_monitor --root ROOT --arm ARM --step STEP --launch-sha LAUNCH_SHA --whisper WHISPER --qwen QWEN --simulsense SIMULSENSE`。两次调用可顺序复用一张卡。每次复核两臂检查点和此前裁决。等待、排队、推理、计分、文件交接和最后互验均在窗口内，不因排队延长时限。
- `stage01.safety_report` 接收绑定未计分报告的显式逐题判断。decision.json 单独写入，字段见[原接口](PAIRED_GATES.md)。单个分数或进程不能自行放行。训练进程会复算阈值，超时、ABORT、缺票或不一致均停止。

## 一致性和故障

1. 每臂先登记 8 个带随机数的 .live。看到全部 16 个进程后，再写独立新鲜挑战，双方核对完整名单与挑战集合的摘要并互认 joined。旧 .live 无法单独让后到臂开跑。
2. 进度检查、读数据、前向、梯度、更新、写账和等待分别在固定的臂内阶段执行。健康检查与本地操作异常先锁存，按相同顺序归约 [ready, healthy] 的 MIN，异常时不由单个 rank 跳过本臂共识。等待中同一 TCPStore 维持活动。集合调用内部异常、设备挂死、进程被杀或底层 I/O 不返回无法靠后续软件归约解决，必须由平台清退。跨臂文件握手不是容灾事务，进程崩溃后不允许仅凭残存凭据恢复。
3. 到 64、128、250 时，先在追赶窗口等齐两份 .ready，再独立计外部核评时间。复验双方账本前缀、批准、对应轨迹、检查点与阈值。首验后的时限和 ABORT 检查经共识后才写 .ack。末验通过后双方再互认 16 份 final，并复查 ABORT，始终禁止无决定默认通过。
4. 按独立生成的全局种子乱序和 rank 分片逐微批核对 epoch、ID、实载 PCM 摘要和本臂固定配额。账本真实记录 pcm_sha256 和 fixed。每关核对截至该步的全部两臂账本。每臂关卡预期分别为 2,048、4,096、8,000 次访问。.live.done 只表示关闭账本。两臂各自重算全部 16,000 次访问，核对已锁定摘要和各自配额，必须相互验收同一 launch、session、per_arm 和 sha256 的 order_verified.json，收齐 success 并复查 ABORT。任何中途异常、任一作业非成功退出或事后发现 ABORT 均不得宣告整体成功。
5. CPU 测试使用 2×8 个带阻塞归约的线程。覆盖正常、首验后超时、单 rank 异常、旧静态心跳、终局对账失败、ABORT 和末验异常。另测两臂各 16,000 行模拟账本、配额和 PCM 漂移、错误停止元数据、空 token 配正文。真实训练访问仍未发生。

## 计时与版本证据

|项目|当前记录与待验边界|
|---|---|
|等待|拟定追赶 3,600 秒，双 ready 后评审 6,900 秒，启动和关账各自按追赶窗口计限。总时限 64,800 秒，见收口单|
|心跳|15 秒是目标轮询间隔，含检查与归约的实际间隔可能更长。600 秒是未观察到进度的阈值，可能在 614 秒或更晚才触发，阻塞时还会延后|
|通信|HCCL_CONNECT_TIMEOUT=600，HCCL_EXEC_TIMEOUT=600，HCCL_EVENT_TIMEOUT=660，进程组和 TCPStore 超时 600 秒。秒数是试验设定，非同一计时器|
|本次离线镜像|Linux aarch64、torch 2.6.0+cpu、torch_npu 2.6.0、CANN 8.2.RC1，内部版本 V100R001C22SPC001B231，HCCL 8.2.0.0.201。libhccl.so 摘要见收据。双节点探针实测环境见运行摘要，未追踪进程动态加载的库文件|
|官方核对|Ascend 官方文档区分建链超时和通信操作超时，明确事件等待上限须高于执行上限。与 v2.6.0 实现交叉核对。官方 CANN 8.2.RC1 具体产品取值范围页面未能直接访问，不能以新版文档推断目标设备全部兼容性|

参考 [通信域建链超时](https://github.com/Ascend/pytorch/blob/b2d89441991a3882cfb45d0dd89a62983912ce2d/docs/zh/user_guide/troubleshooting/troubleshooting_cases/communication_domain_link_establishment_timeout.md#top)、[HCCL 超时](https://github.com/Ascend/pytorch/blob/b2d89441991a3882cfb45d0dd89a62983912ce2d/docs/zh/user_guide/troubleshooting/troubleshooting_cases/HCCL_timeout.md#top)、[事件等待约束](https://github.com/Ascend/pytorch/blob/b2d89441991a3882cfb45d0dd89a62983912ce2d/docs/en/api/environment_variable/collective_communication/HCCL_EVENT_TIMEOUT.md#usage-constraints)、[2.6.0 读取连接与执行配置](https://github.com/Ascend/pytorch/blob/6e194f85c0f10124e336c21e626acd0e828a6f93/torch_npu/csrc/core/npu/register/OptionsManager.cpp#L159-L183)与[事件检查](https://github.com/Ascend/pytorch/blob/6e194f85c0f10124e336c21e626acd0e828a6f93/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1025-L1045)。

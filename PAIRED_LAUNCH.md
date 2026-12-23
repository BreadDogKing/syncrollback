# G2-A 双臂启动与实测清单

**未获开训或基线许可。** 剩余工作统一按[集中收口单](ONE_PASS_CLOSEOUT.md)组织。 本轮没有申请 NPU。以下是待实机核验的入口和配置。以前单臂验证不能替代本版本的双节点等待和故障退出。

## 启动与审批边界

scripts/submit_paired.sh 采用一个双任务资源组，要求两任务同时分配。每任务 8 NPU、160 CPU、960 GB，合计 16 NPU、320 CPU、1,920 GB。每个节点独立执行一个本地 torchrun，8 个本地进程与一个独立 TCPStore。调度器的任务 RANK 应分别为 0、1，将映射到 fixed0、fixed18。脚本清除外层进程组变量，防止合并成一个 16-rank 训练组。也可在已分配的两台不同节点上分别调用 scripts/run_paired_node.sh，第四参数为相同的 launch 摘要或探针 ID。调度端须禁止自动重试并监管整个资源组。脚本不自动终止其他现有作业。

- 调度主机预设 PARTITION、IMAGE。单独提供只含已核准路径及参数的环境脚本，禁止放入凭据。作业开始时读取该脚本，校验启动脚本散列。环境脚本需设置 JOB_WALL_SECONDS、镜像所需 PYTHONPATH，必要时指定 ASCEND_SETUP。作业总时限尚未确定。脚本依赖 Linux、共享盘、torchrun 及 Ascend 环境，工作节点需能读取同一份锁定代码和配置。
- 只有另获授权时才可以纯通信模式运行。用全新 ID 与新根目录，外层 AUTHORIZED_PROBE_ID 必须与 ID 相同。入口为 `bash scripts/submit_paired.sh probe ROOT ID ENV_FILE`。仅申请探针，不传清单或模型权重，不调用优化器。用 INJECT=none、SECONDS_TO_TEST=6900 测长时等待与恢复，故障场景另用新命名空间和 INJECT=rank 或 abort。大于 600 秒与近目标时长由长时场景覆盖，故障场景按所需注入时间执行。可在一次明确范围和预算的授权中覆盖这些场景，无需逐场重复授权。未执行这些命令。
- 正式模式另需环境变量 CONTROL、PLAN_DIR、STEP_ZERO、WHISPER、QWEN、SIMULSENSE。入口为 `bash scripts/submit_paired.sh train ROOT LAUNCH_SHA ENV_FILE`。此时 ROOT 必须对应获书面许可的全新运行，launch.json 绑定 approval 和冻结零步盲评。审批与基线缺失、散列不符、旧协议或探针目录均不能开训。仅权重检查点仍不支持续跑。

## 一致性和故障

1. 每臂先登记 8 个带随机数的 .live。看到全部 16 个进程后，再写独立新鲜挑战，双方核对完整名单与挑战集合的摘要并互认 joined。旧 .live 无法单独让后到臂开跑。
2. 进度检查、读数据、前向、梯度、更新、写账和等待分别在固定的臂内阶段执行。健康检查与本地操作异常先锁存，按相同顺序归约 [ready, healthy] 的 MIN，异常时不由单个 rank 跳过本臂共识。等待中同一 TCPStore 维持活动。集合调用内部异常、设备挂死、进程被杀或底层 I/O 不返回无法靠后续软件归约解决，必须由平台清退。跨臂文件握手不是容灾事务，进程崩溃后不允许仅凭残存凭据恢复。
3. 到 64、128、250 时，先在追赶窗口等齐两份 .ready，再独立计外部核评时间。复验双方账本前缀、批准、对应轨迹、检查点与阈值。首验后的时限和 ABORT 检查经共识后才写 .ack。末验通过后双方再互认 16 份 final，并复查 ABORT，始终禁止无决定默认通过。
4. 按独立生成的全局种子乱序和 rank 分片逐微批核对 epoch、ID、实载 PCM 摘要和本臂固定配额。账本真实记录 pcm_sha256 和 fixed。每关核对截至该步的全部两臂账本。每臂关卡预期分别为 2,048、4,096、8,000 次访问。.live.done 只表示关闭账本。两臂各自重算全部 16,000 次访问，核对已锁定摘要和各自配额，必须相互验收同一 launch、session、per_arm 和 sha256 的 order_verified.json，收齐 success 并复查 ABORT。任何中途异常、任一作业非成功退出或事后发现 ABORT 均不得宣告整体成功。
5. CPU 测试使用 2×8 个带阻塞归约的线程。覆盖正常、首验后超时、单 rank 异常、旧静态心跳、终局对账失败、ABORT 和末验异常。另测两臂各 16,000 行模拟账本、配额和 PCM 漂移、错误停止元数据、空 token 配正文。真实训练访问仍未发生。

## 计时与版本证据

|项目|当前记录与待验边界|
|---|---|
|等待|追赶和双 ready 后评审分别暂取 7,200 秒。启动、关账也单独计限。真实重叠核评窗口和总时限待测，不能据此签发训练许可|
|心跳|15 秒是目标轮询间隔，含检查与归约的实际间隔可能更长。600 秒是未观察到进度的阈值，可能在 614 秒或更晚才触发，阻塞时还会延后|
|通信|HCCL_CONNECT_TIMEOUT=600，HCCL_EXEC_TIMEOUT=600，HCCL_EVENT_TIMEOUT=660，进程组和 TCPStore 超时 600 秒。秒数是试验设定，非同一计时器|
|本次离线镜像|Linux aarch64、torch 2.6.0+cpu、torch_npu 2.6.0、CANN 8.2.RC1，内部版本 V100R001C22SPC001B231，HCCL 8.2.0.0.201。libhccl.so 摘要见收据。未取得双节点实际设备、驱动或已加载库实测|
|官方核对|Ascend 官方文档区分建链超时和通信操作超时，明确事件等待上限须高于执行上限。与 v2.6.0 实现交叉核对。官方 CANN 8.2.RC1 具体产品取值范围页面未能直接访问，不能以新版文档推断目标设备全部兼容性|

参考 [通信域建链超时](https://github.com/Ascend/pytorch/blob/b2d89441991a3882cfb45d0dd89a62983912ce2d/docs/zh/user_guide/troubleshooting/troubleshooting_cases/communication_domain_link_establishment_timeout.md#top)、[HCCL 超时](https://github.com/Ascend/pytorch/blob/b2d89441991a3882cfb45d0dd89a62983912ce2d/docs/zh/user_guide/troubleshooting/troubleshooting_cases/HCCL_timeout.md#top)、[事件等待约束](https://github.com/Ascend/pytorch/blob/b2d89441991a3882cfb45d0dd89a62983912ce2d/docs/en/api/environment_variable/collective_communication/HCCL_EVENT_TIMEOUT.md#usage-constraints)、[2.6.0 读取连接与执行配置](https://github.com/Ascend/pytorch/blob/6e194f85c0f10124e336c21e626acd0e828a6f93/torch_npu/csrc/core/npu/register/OptionsManager.cpp#L159-L183)与[事件检查](https://github.com/Ascend/pytorch/blob/6e194f85c0f10124e336c21e626acd0e828a6f93/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1025-L1045)。

待授权实测须保留任务时间、两台物理设备和驱动、CANN/HCCL 版本与库散列、torch_npu、建链和恢复时刻、各 rank 轮询间隔、故障注入与最后进程退出时刻。外部核评还需独立记录排队、两臂合计 42 条推理、打包、盲评、回传与验盘耗时。由此核定预算及余量，不能把 CPU 模拟或空闲时间等同于真实评测。正式运行不以零更新探针的结果代替真实终局互认。

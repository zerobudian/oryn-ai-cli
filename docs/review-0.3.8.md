# 0.3.8 Blackwell 与分层 KV 周期交付审计

用户允许调整原设计。交付采用“原生即时块卸载＋固定有界 CPU 池＋全局分层周期”，替代逐会话 10 分钟后才迁移/再驻留 30 分钟。完整说明见 [设计与运行](blackwell-host-kv.md)。30 份 KV 只是容量示例，不是限制或保证。

## 实现与故障边界

- CPU 池按 RAM、cgroup v1/v2、shm 与余量预算，不做无界增长；ZDR 冲突拒绝，不偷偷开启保留。verified 模式需固定池容量。
- GPU 周期只清 prefix，保留 CPU 副本与盐；整代周期/压力清理同时 reset connector，成功后换盐。
- 新准入在到期后排空；active>0 不 reset，不取消正常在途推理。reset 失败不推进计时或盐，不允许新请求绕过。
- >90% GPU 使用、空闲显存<2GiB、RAM 压力或监测失效，拒绝新请求并在空闲时清理；telemetry NaN/非法容量拒绝而不是当作健康。
- 不热缩放已固定 CPU 池。逻辑驱逐不会把预分配 RAM/VRAM 归还操作系统；外部进程持续挤占时保持限流，可停止后选择较小的池重启。不虚构“清空后物理内存必然释放”。
- 默认主力 Blackwell，Ada auto 转 portable；上游源码/兼容路径保留。动态 MTP 既有路径不改。FP8/FP4 是发行权重目标，内部 BF16 不删除。

## CPU 验证

133 项测试通过、零跳过，包括真实服务生命周期的模拟后端、原生 connector 参数、2GiB 预算、cgroup 读数、非有限 telemetry、命名空间保持/轮换、GPU/CPU 清理失败重试、在途排空、压力 429/外部清理和既有 ZDR/MTP/非目标架构基线。上游 AV 的 3 组 CPU 数学检查继续通过。全部原始结果在 [audit-0.3.8](audit-0.3.8/summary.json)。

Ruff F/E9、字节码、固定上游源码契约通过。Bandit 原始告警保留、无 HIGH；新增 subprocess 告警为固定 argv、无 shell 的 nvidia-smi；B108 是只读 /dev/shm 容量检查，不在其中创建不安全临时文件。其他历史告警处置见 [审计说明](audit.md)。

不称“绝对稳定”或 GPU 验收通过：没有执行私有权重或 GPU→RAM→GPU 数据传输、实际混合状态覆盖、长时间运行/负载/吞吐与显存压力实测。CPU 测试确认控制路径和失败行为，上游 connector 执行实际 KV 搬运。容量不够明确拒绝，不能承诺任意 128K 数量都能容纳。

wheel/sdist 已构建，21 项仓库外安装检查通过，原许可证字节完整、MTP 旧开关保留、CPU KV 默认关闭、非法周期配置不写盘。见 [安装检查](audit-0.3.8/package-smoke.json)及 [安装包和 SHA256](../delivery/0.3.8/README.md)。

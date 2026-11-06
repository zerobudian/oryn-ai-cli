# 0.4.0 实现与审查

基线 main `8ed6ef851341de5d66dd64446cea935e84096606`。按用户要求，先以 `a934888` 提交 [计划与验收目标](apple-and-upstream-plan.md)，再实施。本轮交付 Apple 文本后端和显式实验上游补丁；主模型、Metal/CUDA、128K 和性能验收仍未完成。

## 实际改动

- 后端选择 auto/vllm/mlx；Linux 与其他显卡保留原 vLLM 参数和 kernel 策略。Apple 原生 arm64 使用独立 MLX 路径，默认单任务、native dtype、ZDR；模型地址保持空。
- MLX 真正调用本地 load/stream_generate，复用既有鉴权、兼容 API、Responses 文本转换和前台/后台 CLI。加入实际 tokenizer 上下文预算、统一内存指导值、有限输出队列、跨分片 stop、取消与清理保护；不支持的工具/视觉/MTP/长期 KV 等明确阻止。
- macOS 用 psutil 创建时间和 zombie 状态判定进程身份，Linux 继续 /proc start_ticks。超时/取消后原生线程不能结束，或清理失败时，MLX 健康状态失败，由 supervisor 停止独立后端进程组，不能在未清理时复用引擎。
- 独立 vLLM patch 修改 MTP 置信度双缓冲的等待路径。未完成 event 不等待、不换槽、不覆盖 in-flight 缓冲，保留待 reset；当前 GPU 置信度仍更新。默认关闭，只能显式应用并启用在 SM120。目标 sampler、rejection verifier、预算/费用数学及其他架构源码未改。

补丁工具精确验证前后 SHA256、拒绝未知源码、幂等应用/回退及原子写入；可读 diff 和说明见 [upstream/patches](../upstream/patches/README.md)。原始归档保留不动。MLX 的 optional 依赖、MIT 授权与固定版本另有记录，Linux 默认安装不引入 Metal。

## 检查与证据

| 检查 | 已有证据与范围 |
|---|---|
| CPU 回归 | 198 项通过、零跳过；包括实际 ASGI 取消、共享网关协议、macOS 身份、进程健康失败与补丁双缓冲状态机，见 [汇总](audit-0.4.0/summary.json) |
| 请求组合 | 原有 1,200 组边界、11 项上游契约和 AV/缓存 CPU 检查继续通过；不覆盖全部输入或硬件执行 |
| 真 MLX CPU | 随机 tiny Llama 和合成 tokenizer，实际本地权重加载/生成、流式一致性、usage、超限拒绝后继续服务，见 [记录](audit-0.4.0/mlx-cpu.json)；不是 Oryn/Metal 测试 |
| 补丁源码 | 在独立完整解包目录应用，字节码编译、11 项接口契约、AV CPU 数学和仅指定单文件改动核对；原始 8,410 个文件另行逐项验证 |
| 静态与安装 | Ruff F/E9、字节码、安全扫描原始告警和 wheel/sdist 安装检查随 [审计目录](audit-0.4.0/summary.json) 保存；Python 包不是 CUDA/Metal 二进制 |

人工重点审查：后端分支不改变 Linux 默认路径；MLX 不执行 checkpoint remote code、不在服务时下载、不复用跨请求 KV；取消先发信号、清理前不放开引擎；流的最终使用统计和 stop 片段；内存指导值不冒充硬上限；进程身份不只依赖 PID；补丁不读取未完成 D2H、请求槽重置不丢失、原始阻塞路径保留。Bandit 无 HIGH，14 LOW/3 MEDIUM 原始告警保留；新增 apple subprocess 是固定解释器/模块/argv、离线环境和超时，未构造 shell 命令。

## 限制与下一阶段

没有 Apple Silicon、目标 NVIDIA GPU、nvcc 或真实训练权重。未验证 Metal kernel、补丁 CUDA stream/event 顺序、GPU/Mac 吞吐、量化质量、真实模板/LoRA/MTP、视觉或最大 128K。不能声称模型已经在 Mac 跑通或推理取得某个百分比提升。NVFP4 仍排除在验测外，原有 NVIDIA 四组目标不变；Apple 的导出和验收独立进行。

MLX 首版能力边界见 [使用说明](apple-silicon.md)。工具/视觉/MTP/长期 KV 的 Apple 扩展和实验补丁是否默认开启，须由真实支持与实机质量/稳定性/成本证据决定。没有以删减未运行的源码体积充当推理提速。

# Budian AI 0.2.0 交付说明

2026-10-24。新增本地决策融合、超时放行和 GPU 架构策略，并保留完整 vLLM 上游源码。不能等同于所有 GPU/主模型验收项已完成。

本地决策：定位到真正的 IamBusy/OpenJev-0.6B 和 Mapika/decider-0.8b；通过 vLLM ASGI middleware 进程内调用，不使用分类 API。0.6B 保留 LoRA/标量头/校准；0.8B 使用固定官方 SDK。时限内按结果执行，超时未完成按用户要求放行，丢弃迟到结果，限制后台原生执行槽位，保留可选关闭与超时拒绝配置。

硬件策略：Ada、Blackwell SM100、SM120 分开；按 CUDA_VISIBLE_DEVICES 选择设备；混合/其他显卡保留 portable 默认；提供可关闭的分块 prefill/token-batch 搜索起点、手动覆盖、dtype 兼容检查和基线调优矩阵。没有通过强制内核或变更量化元数据冒充优化。新增实际模型 GPU forward/内核对象审查工具和多架构构建辅助工具。

真实验证：33 项 CPU/模拟后端测试通过。另完成真实公开权重的 CPU 数值对照、0.8B smoke 和超时中间件集成。0.6B 已发现安全误判，CPU 时延也超过 250ms；这些结果不能算作安全质量/低延迟验收通过。完整原始 JSON 报告随源码保存。

源码保留：vLLM 固定 commit 完整归档，原始 8,410 文件逐一校验无改动，不删除其他 GPU/ROCm/CPU 分支；原始 OpenJev、Decider 源码归档和许可证一并提供。完整历史通过 Git bundle 备份。Python wheel/sdist 和字节码编译可在当前环境完成；缺 NVCC/GPU，未完成 CUDA 二进制编译。

仍缺：用户真实 FP8 + LoRA 权重、训练/合并配置和四款目标 NVIDIA 实机。真实主模型 MX 转换、内核/CUDA、MTP 加速、128K 质量/稳定性、并发性能均未完成。不得把本次调度候选和 CPU smoke 称为完成这些专项验收。

公开决策权重保存在当前工作区，并记录固定仓库版本，可由 safety-download 重建；不包含在 wheel 或源码包中。第三方归档保留各自许可证，构建环境依赖不以一个通用 CUDA wheel 冒充。

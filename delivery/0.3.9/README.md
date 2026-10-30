# Oryn AI CLI 0.3.9

本轮全代码审查修复缓存 reset 接入、整数溢出、验测脚本导入、MTP 调优候选、严格构建检查和备份恢复覆盖风险。完整发现与 Blackwell 性能边界见 [审查报告](../../docs/review-0.3.9.md)。

141 项 CPU 测试零失败/零跳过，原生 AV 数学与缓存处理函数 CPU 集成检查通过；23 项独立安装包检查通过。没有进行真实主模型、CUDA/GPU 编译、KV 搬运或性能验收。

文件：oryn_ai_cli-0.3.9-py3-none-any.whl、oryn_ai_cli-0.3.9.tar.gz；哈希见 SHA256SUMS.txt。wheel 为 Python 控制层与插件，sdist 为项目源码/说明/验测工具，不包含 vLLM/CUDA 二进制。完整多平台上游归档仍在仓库 upstream/，原始 8,410 个常规文件完整未改。

在匹配部署工具链的环境安装 wheel；推理依赖的 CUDA、PyTorch、vLLM 及可选 backend 由部署环境安装并验证。模型地址保持空白，需提供实际已合并模型。升级服务前先停止旧进程。

Linux 重建、仓库外安装验测及原生 vLLM 编译尝试见 [Linux 构建记录](../../docs/linux-build.md)。

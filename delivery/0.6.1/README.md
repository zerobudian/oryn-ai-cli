# Oryn AI CLI 0.6.1 Python 分发包

wheel 和 sdist 由本轮冻结源码构建，SHA256 见同目录 SHA256SUMS.txt；安装后在源码目录外执行 33 项检查，38 个自有模块逐字节核对，sdist 全部 Python 工具核对。原始源码、全部历史与最终 merge commit 在独立完整源码 ZIP/Git bundle/交付回执中，包自身不递归包含自己的哈希报告。

这些是 Python 构建物，不含主模型、CUDA 原生二进制或完整离线依赖镜像。源码级恢复和安装入口见 docs/delivery-verification.md；GPU、Apple Metal、Oryn、128K、MTP 性能与四组真实量化/KV 验收仍待硬件和权重。NVFP4 不在验收范围。

# Oryn AI CLI 0.6.2

本轮 Python wheel/sdist；SHA256 见 SHA256SUMS.txt。39 个模块逐字节核对，34 项隔离安装检查，sdist 全部 Python 工具核对；不把 Python 包叫作 CUDA 编译产物，不包含用户模型权重。

新增客户端公开事件收尾方法、生产/GPU 烟测环境一致性修复和四组串行独立烟测入口。真实 Oryn、NVIDIA/Metal、128K 质量、MTP 收益和吞吐仍受硬件/权重条件阻断；四组标签与一次 forward 均不能冒充质量/性能验收，NVFP4 不在矩阵内。

完整源码、原始上游归档、全部历史与最终 main CI/云端字节验证另绑定交付回执。旧版本分发物保留，包不递归包含自己的 SHA 报告。

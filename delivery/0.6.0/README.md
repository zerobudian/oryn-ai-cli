# Oryn AI CLI 0.6.0 Python 发行包

本目录 wheel/sdist 是 Linux CPU 环境构建并在仓库外安装核对的自有 Python 控制层，不包含模型、vLLM wheel、MLX runtime 或 CUDA 原生二进制。完整原始第三方源码在 Git 仓库与另附完整源码 ZIP 的 upstream/archives/ 中；完整提交历史在 Git bundle 中。sdist 不代替完整源码/归档备份，完整审计需要完整 checkout。

```bash
sha256sum -c SHA256SUMS.txt
python -m pip install oryn_ai_cli-0.6.0-py3-none-any.whl
oryn init
oryn admission-plan
# 按实际设备准备匹配的 vLLM/CUDA 或 Apple MLX 环境，填写真实模型路径后启动。
```

默认启用有界自适应准入、有限公平队列、动态 Retry-After 和 token 预约；可用 --no-adaptive-admission 恢复静态路径。模型仓库 URL/Repo ID 仍为空。示例、边界和恢复命令见 docs/adaptive-serving.md；精确 CPU/安装结果见 docs/audit-0.6.0/。

没有真实 Oryn、GPU/Metal、128K、四组权重/KV 质量或吞吐验收。NVFP4 不在测试范围。实验 D2H 仍关闭；已验证的 CPU 单步 AV 方法需全 SM120、实际 adaptive MTP 与源哈希匹配才尝试启用。

# Oryn AI CLI 0.3.12

面向 AutoDL 5090 32GB / 90GB RAM，减少纯文本视觉维护调用、提前检查 CPU KV 准入、分块计算 MX 误差；新增 SM120 CUDA 12.8–13.0 版本约束。其他架构的原有执行策略和上游源码完整保留。

```bash
python -m pip install delivery/0.3.12/oryn_ai_cli-0.3.12-py3-none-any.whl
```

纯 Python wheel/sdist；不包含 CUDA 二进制、PyTorch/vLLM 环境或真实模型。174 项 CPU 回归、安装检查与审查记录见 docs/audit-0.3.12，使用说明和单次 CPU 统计测量边界见 docs/autodl-5090-optimization.md。CPU 结果不代表真实模型或 GPU 加速。

NVFP4 优先推荐，标准 FP4／MXFP4 回退需单独检查点；NVFP4 仍未测试，不加入既有四组验收矩阵。在本目录执行 sha256sum -c SHA256SUMS.txt 检查包文件。

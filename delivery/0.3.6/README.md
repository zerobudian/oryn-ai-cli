# Oryn AI CLI 0.3.6

本轮代码审计构建的 wheel 与源码包，校验值见 SHA256SUMS.txt。

```bash
sha256sum -c SHA256SUMS.txt
python -m pip install oryn_ai_cli-0.3.6-py3-none-any.whl
```

主推理服务仍需匹配 GPU 的 CUDA/PyTorch/vLLM；包不包含 CUDA 原生二进制、模型权重或完整上游归档。完整上游在仓库 upstream/ 下。

审计结果与剩余能力见 [全面审计报告](../../docs/review-2026-10-25.md)。构建和 CPU 检查不表示 GPU、128K、MTP 或模型质量验收。

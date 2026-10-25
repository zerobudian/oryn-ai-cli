# Oryn AI CLI 0.3.7

MTP 开启后默认自适应验证。wheel/sdist 不含 CUDA 二进制或主模型权重；完整上游源码保留在仓库 upstream/。

```bash
sha256sum -c SHA256SUMS.txt
python -m pip install oryn_ai_cli-0.3.7-py3-none-any.whl
```

[功能与兼容限制](../../docs/mtp-adaptive-verification.md)、[本轮代码审计](../../docs/review-0.3.7.md)。CPU 验测不等于 GPU/真实权重/性能验证。

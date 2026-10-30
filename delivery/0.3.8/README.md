# Oryn AI CLI 0.3.8

Blackwell 主力路径、原生 CPU KV 有界池与全局分层周期回收。

```bash
sha256sum -c SHA256SUMS.txt
python -m pip install oryn_ai_cli-0.3.8-py3-none-any.whl
```

包不包含模型权重或 CUDA 原生编译产物。完整上游源码仍在仓库 upstream/。

[调整后方案与配置](../../docs/blackwell-host-kv.md)、[CPU 审计与未验证边界](../../docs/review-0.3.8.md)。GPU 搬运、模型质量、长期稳定性和性能均未实测。

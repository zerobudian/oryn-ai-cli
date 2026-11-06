# Oryn AI CLI 0.4.0

共享 CLI/API，Linux/NVIDIA 保留 vLLM，Apple Silicon 增加独立 MLX 文本后端。Apple 首版仅单任务、ZDR 和 checkpoint 原生 KV；工具、视觉、MTP、保留 KV 与 CUDA 格式迁移暂不支持，见 docs/apple-silicon.md。

```bash
python -m pip install delivery/0.4.0/oryn_ai_cli-0.4.0-py3-none-any.whl
# Apple Silicon 额外安装平台依赖（引号保护 shell 的 []）
python -m pip install 'delivery/0.4.0/oryn_ai_cli-0.4.0-py3-none-any.whl[apple]'
```

纯 Python wheel/sdist，不含 CUDA/Metal 编译产物、MLX/vLLM 运行时或模型。独立完整源码 ZIP 包含原始 vLLM 归档和可读上游补丁；sdist 包含补丁和工具，但不捆绑完整 vLLM 归档。默认关闭的 SM120/MTP 补丁须显式校验/应用、构建、安装和开启，见 upstream/patches/README.md。所有其他架构源码与默认策略保留。

198 项 CPU 回归、真实随机小模型 MLX CPU 烟测和包安装证据见 docs/audit-0.4.0。没有 Apple Metal、真实主模型或补丁 CUDA 的质量/性能结论。NVFP4 仍未测试，NVIDIA 四组验收范围不变。在本目录执行 sha256sum -c SHA256SUMS.txt 校验。

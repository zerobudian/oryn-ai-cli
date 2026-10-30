# Oryn AI CLI 0.3.10 交付

Linux 上构建的纯 Python wheel 与 sdist，包含控制层和插件；不包含 CUDA/PyTorch/vLLM 二进制或模型权重。

```bash
python -m pip install delivery/0.3.10/oryn_ai_cli-0.3.10-py3-none-any.whl
# 先在目标机器另行安装匹配的 CUDA PyTorch/vLLM，再用实际模型：
oryn serve /path/to/merged-model --served-model-name oryn --max-model-len 32768
```

在本目录运行 `sha256sum -c SHA256SUMS.txt` 验证包文件。源码、审计和全部配置文档见仓库 `docs/README.md`；23 项安装检查和 163 项 CPU 测试不代替 GPU/主模型验收。发行精度目标为 FP8/FP4 权重与 BF16/FP8 KV。

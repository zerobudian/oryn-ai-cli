# Oryn AI CLI 0.3.11

Blackwell 推荐顺序：NVFP4 优先，标准 FP4／MXFP4 回退。NVFP4 仅预留原生加载，未测试，不在现有四组权重/KV 验收范围内。回退需要单独导出的检查点，不在线转换或自动替换模型。

```bash
python -m pip install delivery/0.3.11/oryn_ai_cli-0.3.11-py3-none-any.whl
```

这是纯 Python wheel/sdist，目标机器仍需另行安装匹配的 CUDA PyTorch/vLLM、kernel 依赖和实际权重。使用和限制见仓库 docs/nvfp4-compatibility.md；软件回归与静态审查见 docs/review-0.3.11.md，23 项安装检查不代表 NVFP4 已试载。在本目录执行 sha256sum -c SHA256SUMS.txt 检查包文件。

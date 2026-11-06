# Oryn AI CLI 0.5.0

Apple 图片后端实际接入 MLX-VLM；文本仍为 MLX-LM，NVIDIA 保留 vLLM。图片主入口为 Chat Completions，Base64 PNG/JPEG/WebP。图片排序、单次 processor、视觉 token 预算、输入/像素限制、取消和 ZDR 清理等见 docs/vision-optimization.md；完整审查与原始证据见 docs/review-0.5.0.md、docs/audit-0.5.0/。

```bash
python -m pip install delivery/0.5.0/oryn_ai_cli-0.5.0-py3-none-any.whl
# Apple Silicon 图片依赖：
python -m pip install 'delivery/0.5.0/oryn_ai_cli-0.5.0-py3-none-any.whl[apple-vision]'
```

纯 Python wheel/sdist，未编译 CUDA/Metal，不含推理运行时或模型。完整源码 ZIP 另外保留原始 vLLM 全部源码归档和可选 MTP patch；sdist 不捆绑完整 vLLM 归档。MIT 许可原文已保留。

223 项 CPU 回归、真实随机小视觉模型 CPU 烟测和安装检查通过，不等于 Apple Metal/Oryn 实际模型质量、128K 或 GPU 性能通过。校验阶段的临时 Python 分配降低不代表完整推理提速。NVFP4 仍未测试，既定 NVIDIA 四组精度目标不变。此目录执行 sha256sum -c SHA256SUMS.txt 核验包文件。

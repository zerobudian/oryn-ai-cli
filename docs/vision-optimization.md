# 图片后端与专项优化（0.5.0）

NVIDIA 使用实际 vLLM 视觉组件；Apple 在 `vision_enabled=true` 时使用 MLX-VLM 0.7.12，文本模型仍使用 MLX-LM。两者共享鉴权、OpenAI 网关、图片 Base64 和流式接口。模型地址仍为空，不推定尚未提供的 Oryn 权重已能加载或通过视觉评估。

## 启动

```bash
# Apple Silicon：原生 arm64 Python，实际合并导出的 MLX-VLM 权重
python -m pip install '.[apple-vision]'
oryn serve /path/to/merged-mlx-vlm --backend mlx --enable-vision \
  --config apple-vision.json --max-model-len 8192

# NVIDIA：先安装匹配的 vLLM/CUDA 环境；不自动升级工具链
oryn serve /path/to/merged-model --enable-vision --max-model-len 32768
```

Apple 首次配置保持单任务、ZDR、原生 dtype、关闭工具调用，示例见 [apple-vision.json](../examples/apple-vision.json)。必须有实际 vision_config、完整视觉模块和 processor。仅从本地加载，禁止 checkpoint 的 Python model_file；`trust_remote_code=False` 和 offline 仍保留。MLX-VLM 运行时及模型权重不在本项目 wheel 内。

请求按 OpenAI 的 user message content 顺序发送 `text`、`image_url`；图片 URL 必须是 `data:image/png;base64,...`、JPEG 或 WebP。Apple 暂时只支持 `detail=auto`，不接收 assistant/system 图片、动画、外部 URL、视频或音频，不静默挪动历史图片位置。图片 Responses 输入仍受既有网关支持范围限制，Chat Completions 为图片主接口。

## 实际优化与边界

| 改动 | 效果与条件 |
|---|---|
| Base64 分块校验 | 两后端的网关按 64KiB 编码块验证，不再临时创建整张解码文件及整段 ASCII 副本。只验证编码/字节预算，不冒充完整图像 codec 验证 |
| 请求内重复验证复用 | 相同 data URL 在该请求只做一次 Base64 校验；图片次数仍按所有出现位置计数。不跨请求保存验证结果 |
| HMAC 分块 | 保持现有 session 图片 UUID 的输入字节和结果，避免整张 Base64 的额外 ASCII 分配；ZDR 仍使用独立随机 UUID |
| Apple 请求内解码复用 | 相同图片只解码一次，保留所有出现次数与顺序；不删除重复图片的语义占位，也不跨请求缓存图片/特征/KV |
| Apple 单次 processor | 用实际 processor 展开图片 token 后检查 prompt+output，再把同一份 input_ids、pixel_values、mask、grid 等元数据交给生成，绕过库的第二次 processor |
| 视觉 prefill | 沿用 MLX-VLM 原生一次视觉编码/投影与分块语言 prefill；传入 mlx_prefill_step_size=512 候选值，不把 pixel_values 重新送进每个 decode。库按真实模型决定是否能分块，不声称所有架构都相同 |
| NVIDIA 图片预算 | 同步 vision_max_images 为 `--limit-mm-per-prompt`/离线同名选项；保留 mm processor cache=0 和既有 kernel 顺序。减少无约束的图片预算，不声称测得显存/速度收益 |
| 取消与清理 | 解码/processor 后检查取消，关闭每请求图片和生成器再释放引擎。私有 reset 接口在清理尚未完成时拒绝成功响应，避免网关永久卡在不存在的接口上 |

默认最多 8 张图片出现次数、单张压缩文件解码字节最多 16MiB；仍受整个 HTTP body 默认 32MiB 限制。Apple 在进入 PNG/JPEG/WebP codec 前读取尺寸，默认单图 2,000 万像素、全请求 4,000 万像素；全请求剩余预算在下一张解码前检查。重复图的像素按出现次数计入，避免 processor 后续重复展开超预算。NVIDIA 的像素/裁剪规则仍属于实际 vLLM processor，不把 Apple 像素选项说成通用 CUDA 参数。

视频：NVIDIA 路径接受 `data:video/mp4` 与 `data:video/webm` 内联 Base64（可选 `fps` 1..120），只流式校验 Base64、容器头和字节预算（默认最多 4 段、单段 8MiB、全请求 16MiB），不解码视频帧；实际帧采样与视觉编码仍由后端多模态引擎完成。Apple 路径仍不支持视频。

这些是输入、预处理和内存工作量优化，没有新增 Metal/CUDA kernel，也没有宣称视觉 encoder 的 GPU 速度提升。外部进程、原生 allocator、decoder 和模型 workspace 仍可能导致资源不足；内存检查不是物理 OOM 保证。

## 兼容与审查修复

实际 CPU 烟测发现，MLX-VLM 的部分 processor 会把 tokenizer 的 padding 等参数传给严格的 HF image processor。适配器仅对声明了 typed kwargs 的图像 processor，过滤它未声明的已知文本参数；tokenizer 参数保持原样，图像 processor 声明的同名参数仍传递。不通过全局 monkeypatch 修改 Transformers 或其他显卡路径。

断连探测有时会吞掉 task cancellation。已加入独立停止信号，防止交接流式响应时等待完整生成，或在有限队列填满后死锁。新增超过队列容量的流回归，并检查图片 processor 期间取消、模拟 OOM、清理失败、后续重试及错误类型。

## 测量口径

一次独立 CPU 对照：8MiB 合成 Base64 payload，输入字符串在 tracemalloc 启动前分配，旧校验与分块校验均解出 8,388,608 字节。临时 Python 分配峰值约 **21.3MiB → 225KiB**；原始单次时间与数据见 [记录](audit-0.5.0/vision-validation-benchmark.json)。这不是完整图片解码、进程 RSS、Metal/CUDA、模型吞吐或视觉质量基准。

[真实视觉 CPU 烟测](audit-0.5.0/vlm-cpu.json) 使用随机 tiny Llava、合成 tokenizer/processor 和生成的 RGB 图片。实际加载视觉权重，执行图像 encoder/projector/decoder，验证单次预处理/编码、图文 token 预算、纯文本跳过 encoder、历史多图、SSE/usage 和私有清理接口。它不是 Oryn/Qwen、Apple Metal、NVIDIA 或质量验收。

完整审查、未验证项见 [0.5.0 报告](review-0.5.0.md)，使用边界见 [Apple 文档](apple-silicon.md)。真实模型的视觉评估、128K、四组 NVIDIA 权重/KV、MTP 收益和 GPU A/B 仍需独立验收；NVFP4 仍排除在测试范围外。

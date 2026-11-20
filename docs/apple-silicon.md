# Apple Silicon 图文后端（0.5.0）

Oryn 可以选择 vLLM/CUDA 或本地 MLX。`inference_backend=auto` 在原生 macOS arm64 选择 MLX，其余环境保持 vLLM。不会在缺少 Metal 时偷偷回退到 CPU，也不会把 NVIDIA 的 kernel、KV 卸载池或 NVFP4 检查点当成 Metal 实现。

文本调用 MLX-LM；vision_enabled=true 时实际调用 MLX-VLM 0.7.12 的模型、图像 processor 和生成路径。两条路径均有独立 Linux MLX CPU 的随机小模型烟测。**尚无 Apple Metal、真实 Oryn 权重、128K、真实模型视觉质量、MTP 或吞吐验收**；verified 模式因此暂不支持 Apple。模型仓库和 Apple 导出路径仍待用户提供，默认没有临时地址。

## 安装与启动

在 Apple Silicon 上使用原生 arm64 Python 3.11+，建议 macOS 15 或更新版本，具体以固定 MLX wheel 的系统要求为准。Rosetta 的 x86_64 Python 不会自动选择 MLX。

```bash
python -m pip install '.[apple]'
oryn serve /path/to/merged-mlx-model --backend mlx --config apple.json \
  --served-model-name oryn --max-model-len 8192
```

`apple.json` 首次创建时选择单任务、checkpoint 原生 dtype、关闭自动工具调用。使用新的配置文件，不覆盖已有 NVIDIA 服务配置。API key 与原有 CLI 一样：环境变量优先，否则保存在 state_dir 的 owner-only 文件，密钥不写入配置。模型目录必须是实际合并并导出的本地权重；运行服务时设置 HF/Transformers offline，并关闭 remote code。

也可以复制 [配置示例](../examples/apple-silicon.json)，填写本地 `repository.path`，随后执行：

```bash
oryn --config apple.json backend-plan
oryn --config apple.json preflight
oryn --config apple.json start
oryn --config apple.json status
oryn --config apple.json stop
```

图片模式可使用 [Apple 图片配置](../examples/apple-vision.json)，或首次启动时添加 `--enable-vision`。图片安装和启动命令：

```bash
python -m pip install '.[apple-vision]'
oryn serve /path/to/merged-mlx-vlm --backend mlx --enable-vision --config apple-vision.json \
  --served-model-name oryn --max-model-len 8192
```

MLX 依赖为按平台安装的可选项：mlx-lm 0.32.2、mlx 0.32.4、Transformers 5.x 和 psutil 7.x。Linux 默认安装不引入这些运行时。依赖许可见 [第三方说明](../THIRD_PARTY_NOTICES.md)。

## 当前能力矩阵

| 能力 | Apple 当前能力 |
|---|---|
| 本地文本 chat/completions | 支持，受真实模型类和 tokenizer 支持限制 |
| SSE、usage、温度、top_p、32-bit seed、文本 stop | 支持；stop 跨分片匹配，不输出未完成的 stop 前缀 |
| 文本 Responses 子集 | 复用现有网关转换；与原有无状态边界相同 |
| n / 并行执行 | n=1，max_num_seqs=1，单个 MLX 专用线程 |
| 数据留存 | 仅 ZDR；每请求独立 prompt KV，不持久化请求或 KV |
| 工具调用、结构化输出、logprobs、非零惩罚、logit bias、echo | 暂不支持，明确返回错误，不静默丢弃有语义的设置 |
| 图片 | vision_enabled=true + apple-vision 依赖 + 实际 MLX-VLM 导出，接受内联 PNG/JPEG/WebP；CPU 路径已测，Metal/真实模型未验收 |
| 原生 MTP、CUDA parser/graph/backend 选项 | 暂不支持，配置预检阻止 |
| 长期 KV、CPU KV 卸载 | 暂不支持；统一内存不是显存之外的第二个容量池 |
| NVIDIA INT4/MXFP4 × BF16/FP8 KV 四组验收 | 当前目标；Apple 独立记录，不替代该矩阵 |

MLX 导出可使用原生 affine 4/8-bit（group_size 32/64/128）及高精度中间权重。原生逐层量化表同样逐项检查。不能把 CUDA FP8/MX/NVFP4 目录改名来接入；本轮没有通用 CUDA→MLX 转换器。需先证明 LoRA 合并正确，再用实际支持的 MLX 导出路径转换并独立评估；不能推定 MTP/视觉会自动保留。MLX 实际 model class 和 tokenizer 仍在真实加载时验证。

## 统一内存与生命周期

自动内存预算取 Metal 推荐工作集、物理内存扣除系统 reserve、当前可用内存扣除 reserve 的最小值。手动 `mlx_memory_limit_gib` 不得超过这个上限。`mlx_cache_limit_mib` 只限制 MLX 空闲分配器缓存，不是用户 KV 容量。默认 prefill_step_size=512，以限制每次 prefill 的工作量；不声称该候选在所有 Mac 上最快。

加载前检查权重磁盘大小这一容量下界；每次生成前和生成中周期检查资源，且按实际 tokenizer 验证 prompt+输出预算。MLX memory_limit 是分配指导值，不是操作系统物理隔离，不能保证避免所有原生 OOM 或外部进程抢占。不修改 sysctl、swap 或系统 wired memory 设置；MLX-LM 自身的有线内存上下文保持原行为。

请求取消先设置取消信号；下一次 prefill 回调/解码产出时停止，关闭生成器并同步/清理空闲缓存，清理完成前保持引擎占用。缓冲输出队列有界，不能因慢客户端无限增长。清理失败或原生任务在取消/请求超时后超过 shutdown_timeout_seconds 仍未结束，将健康状态标为不可用；supervisor 监控并停止该后端进程组，需要重启服务，不伪装继续可用。C++ 调用无法由 Python 安全强杀线程，最终由独立后端进程的终止/kill 超时收束。

ZDR 仍指应用不持久化请求；不承诺物理内存清零、系统 swap、外部监控或代理的数据留存行为。有限统一内存不意味着能容纳任意数量的 128K KV。

## 已做的验证

- 新增后端选择、macOS PID 重用、上下文/格式/内存门禁、鉴权、协议、取消、清理失败和共享网关回归。
- 0.5.0 的 [文本 CPU 复核](audit-0.5.0/mlx-cpu.json) 和 [视觉 CPU 烟测](audit-0.5.0/vlm-cpu.json) 独立记录当前真实库调用，不代表 Metal 或主模型通过。
- [真实 MLX CPU 烟测](audit-0.4.0/mlx-cpu.json)：随机 tiny Llama + 合成 tokenizer，真实加载并执行生成；流式/非流式 greedy 内容与 usage 一致，超长输入被拒绝后引擎仍可用。这不是 Oryn 或 Metal 测试。
- 来源与固定版本的 [接口记录](audit-0.4.0/mlx-sources.json)。0.4.0 历史状态见 [旧版审查](review-0.4.0.md)；本轮见 [0.5.0 审查](review-0.5.0.md)。

图片处理、专项优化及其范围见 [0.5.0 图片说明](vision-optimization.md) 和 [审查报告](review-0.5.0.md)。后续 Apple 硬件验收应覆盖真实导出权重、数值/视觉质量、实际模板、内存压力、取消、长上下文、TTFT/TPOT/吞吐；据结果决定并发、保留 KV、工具和 MTP 的后续扩展。

## 0.6.0 稳定性补充

网关自适应准入不突破 Apple 单任务限制；CPU 文本/视觉烟测继续独立执行。请求总期限到达时明确返回错误，原生线程仍占有执行槽，直到完成清理；慢或卡住的原生调用不能被伪装为已取消成功。图片在颜色转换等步骤分配失败时也显式关闭已创建 raster。流式交接的断连探测停止后立即退出，避免吞掉取消后额外等待轮询。相关回归及边界见 [本轮审查](review-0.6.0.md) 和 [统一准入](adaptive-serving.md)。

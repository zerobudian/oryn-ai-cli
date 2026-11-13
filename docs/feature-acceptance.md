# 功能与验收证据矩阵（0.6.2）

“实现”指存在实际调用路径；CPU 回归、模拟后端、真实 tiny forward、固定上游源码契约和目标硬件验收是不同证据。本轮不是重新宣称历史功能为新增功能。当前无实际 Oryn 权重、NVIDIA GPU、Apple Silicon 或 nvcc。

| 需求 | 用户入口 → 实际路径 | 已有可执行证据 | 尚需真实模型/硬件验证 |
|---|---|---|---|
| GPU、CUDA 与资源识别 | `gpu/cuda-plan/recommend` → hardware/cuda_compat/optimization | test_cuda_compat、test_optimization、test_core；NVIDIA 固定文档记录 | 真机驱动、SM120、外部显存竞争 |
| 空来源、HF 优先/MC 备用、Revision/校验 | `config/download/serve` → repository | test_repository、test_cli、安装验证；不猜 MC 镜像或地区 | 用户最终仓库、权限、下载网络；权重未训练完，默认仍为空 |
| 模型结构和 LoRA 目标 | `inspect/inspect-adapter/conversion-template` → model | test_core、test_conversion、safetensors fixture | 实际 Q/K/V/O、FFN、MTP 与视觉配置 |
| FP8 + BF16 LoRA 合并与 MX 编码 | `convert --recipe` → conversion | CPU 真实小张量、scale、布局、哈希、拒绝/原子发布回归 | 实际合并质量；不是对未知权重承诺自动转换 |
| 模块精度和加载 | `preflight/start` → vllm_quant/vllm_plugin | test_vllm_plugin、固定上游量化构造/loader 契约 | 每层 kernel、shape、scale 格式与四组 GPU forward |
| Blackwell 性能候选与其他卡回退 | `optimization-plan/serve` → rtx_policy/rtx_kernels/rtx_vllm_linear | test_rtx_policy/kernels、test_optimization；版本/架构与元数据门禁 | 5090、PRO5000/6000 性能和数值；其他路径仍保留 |
| MTP 自适应验证 | `mtp-plan/--enable-mtp` → speculation → 原生 vLLM | test_speculation、真实上游 CPU 成本/概率、15 项源码契约 | Oryn MTP 加载、质量与 draft/verify 实际收益 |
| MTP CPU 优化与实验补丁 | 开关/patch 工具 → av_cpu/upstream_patches | 原/优化 CPU 精确对照、apply/revert、源哈希 | D2H 实验补丁保持 off；没有 GPU 加速认证 |
| CUDA Graph/chunked prefill | `serve` 显式参数与 resolve | runtime 命令/参数契约、关闭/手动覆盖测试 | CUDA Graph 捕获、实际 TTFT/TPOT、OOM |
| 128K 与真实输入/输出预算 | `--max-model-len` → request_budget/后端 tokenizer | test_admission、test_adaptive_gateway；131072 边界与更小引擎上限 | 模型/模板/视觉展开、RoPE 支持与 128K 质量；无静默裁剪 |
| 自适应并发/有限公平队列 | `admission-plan/serve` → admission/gateway | 单调时钟回放、老化、长短混合、n>1、过期信号和关闭基线 | 资源账本不是 CUDA allocator 容量证明 |
| 动态 429 | gateway 准入与 backend_overloaded | 实际 SDK RateLimitError、Retry-After、队列满/取消回归 | 不保证任意负载下全部生成成功；不自动重放工具/流 |
| FP8/BF16 KV、原生 RAM offload | `host-kv-plan` → OffloadingConnector/资源 guard | test_host_kv、test_backend_cache、原生零引用 LRU 契约 | GPU/RAM 真实迁移与恢复；不是逐会话 decode 快照 |
| TTL、压力回收 | gateway 全局周期 → 安全空闲 native reset | reset 失败阻断、全局周期、压力/冷却回归 | 不是逐会话精确 TTL；不承诺 30 份 128K |
| ZDR/仅 KV/日志+KV | `--retention` → gateway/后端缓存配置 | 隔离、认证、ZDR 空目录、图片清理和合成故障回放 | 系统 swap/运维采集需运营者配置；ZDR 不保留跨请求 KV |
| Chat/Completions/工具调用 | `/v1/chat/completions` 等 → normalization → backend | test_compatibility、test_gateway、真实 SDK 严格 Chat/工具；非等价或隔离字段拒绝 | 实际模型模板/parser 和工具质量 |
| Stateless Responses | `/v1/responses` → Responses bridge → 同一 Chat 路径 | SDK 3.46.0 严格模型、text/tool/stream/error/length、HTTP socket | 不支持持久 conversation、previous_response_id、background、include 富化/logprobs；Chat logprobs 仍可原生透传 |
| 错误、SSE 和取消 | ManagedStreamingResponse → finalizer | 真实 HTTP 部分流关闭，原生 fixture 关闭信号、故障循环、状态归零 | 合成后端取消不证明 GPU 原生任务停止；Apple 持续占位直到退出 |
| NVIDIA 图片输入 | Base64 → vision → vLLM 多模态接口 | test_vision、请求内复用和图片预算、上游 limit-mm 契约；真实 SDK PNG 的 Chat/Responses detail 传输与冲突拒绝 | 目标模型视觉能力和 kernel/encoder 性能 |
| Apple 文本与图像 | backend-plan/serve → MLX-LM / MLX-VLM | 真实库随机 tiny CPU 文本、encoder/projector/decoder forward；processor 一次、取消/清理回归 | Apple Silicon/Metal、实际 Oryn 与内存压力 |
| 可选本地安全与超时放行 | safety-download/配置 → middleware 本地模型 | test_local_safety、历史公开权重真实 CPU 记录 | 已知准确率/时延问题未宣称通过；可关闭，超时默认放行 |
| 服务生命周期、配置恢复 | start/status/stop/restore-ready-config → worker/runtime/recovery；可生成 systemd 用户服务单元 | 进程归属、状态权限、原子保存、不覆盖、watchdog、systemd 单元语法与 CPU 回归 | systemd 服务需目标机器安装并配置启动环境，实际机器重启未验证；最近就绪不等于质量/性能“最近最佳”；执行后 CUDA 故障不热换 kernel |
| 性能/质量报告工具 | oryn-bench/oryn-eval、validate_gpu | test_benchmark/evaluation/gpu_harness；无结果不报告成功 | INT4/MXFP4 × BF16/FP8 KV 四组、needle、视觉、MTP、32K–128K/并发实测 |
| 完整源码/历史/许可证 | tools/delivery.py package/verify | ZIP 每文件哈希、Git bundle/fsck、双恢复一致、上游归档；安装包工具字节校验 | 云端仅元数据读回，除非另外下载，不声称云端字节哈希通过 |

NVFP4 仍是原生兼容预留/推荐候选，**不进入本轮四组验收**。CPU 正确性和接口存在均不代表已测最快 GPU 路径。当前 SDK `responses.stream().get_final_response()` 仅收集 completed；需要处理长度截断时迭代 `response.incomplete` 事件，不把它改名为 completed。

0.6.2 补充：Responses 收尾使用 [公开事件兼容方法](response-client-and-matrix.md)处理 incomplete，原 SDK 自身限制未全局改动；四组 smoke 协调器严格不标质量/性能验收通过；0.6.1 云端 ZIP/bundle 已补独立字节 SHA 与完整恢复，0.6.2 最终云端结果另绑定交付回执。

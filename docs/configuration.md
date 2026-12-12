# 全部配置参考（0.6.0）

配置是 JSON；`oryn init` 生成默认文件，`oryn config show` 展示当前配置，`oryn config set 字段 JSON值` 校验并原子保存。嵌套仓库字段使用 `repository.repo_id` 等名称。路径以配置文件所在目录为基准；CLI `serve` 的显式启动参数会保存覆盖值。没有热更新，修改运行参数后需重启；改变 state_dir 前先用原配置停止服务。

本表逐项对应当前 Config / Repository 的全部字段。当前目标模型是 `Qwen/Qwen4-35B-A3B`（官方 BF16/FP8，native NVFP4 KV / FP8 indexer；见 [Qwen4 目标模型说明](qwen4-35b-a3b.md)）。与模型族相关的启动项（`trust_remote_code`、`auto_fit_context` 的 `-1` 自动 fit、`kv_cache_dtype=nvfp4`、`indexer_kv_dtype`、`qwen4` 解析器、MTP 默认值）由 `budian/model_profile.py` 的声明 profile 提供默认值，配置/CLI 显式值优先。权重加载由实际 checkpoint 的 quantization_config 决定，不通过修改 dtype 字符串伪造转换；FP8/INT4/MX 转换能力作为兼容性与可选路径保留。

## 仓库字段

默认配置中 URL、ID、版本与路径仍为空（示例配置不代表已配置目标模型）。目标仓库为 `Qwen/Qwen4-35B-A3B`（BF16）与 `Qwen/Qwen4-35B-A3B-FP8`（官方 FP8 变体），ModelScope 有 `Qwen/Qwen4-35B-A3B` 镜像。MC 的镜像版本和校验清单必须独立配置。

| 字段 | 默认值 | 含义与约束 |
|---|---|---|
| `repository.provider` | `"auto"` | auto 优先 HF、备用 MC；可选 local/huggingface/modelscope。 |
| `repository.repo_id` | `""` | 主来源仓库 ID 或 HTTPS URL；空表示待配置。 |
| `repository.revision` | `""` | 主来源 revision；HF 成功下载后固定为 commit。 |
| `repository.path` | `""` | 本地已合并模型目录；空表示待配置。 |
| `repository.download_dir` | `"models"` | 主模型下载目录。 |
| `repository.min_free_gib` | `40` | 下载前的空闲磁盘检查门槛，不是下载峰值占用保证。 |
| `repository.checksums` | `{}` | 主来源文件名到小写 SHA256 的映射。 |
| `repository.modelscope_repo_id` | `""` | 自动回退时单独填写的 MC 镜像，不从 HF 名称推断。 |
| `repository.modelscope_revision` | `""` | MC 镜像固定版本。 |
| `repository.modelscope_checksums` | `{}` | MC 镜像完整权重/配置/tokenizer 校验清单。 |
| `repository.connectivity_timeout_seconds` | `3.0` | 两站探测的 HTTP 操作超时，范围 (0,30] 秒，非严格总墙钟预算。 |

## 服务与推理字段

Apple 的 init 和新建 serve 配置会将 max_num_seqs=1、activation_dtype=auto、enable_auto_tool_choice=false；其余默认值继续以 Config 的跨平台基础值为准。既有配置不自动覆盖，约束见 [Apple 说明](apple-silicon.md)。

| 新增字段 | 默认值 | 含义与约束 |
|---|---|---|
| `inference_backend` | `"auto"` | auto 在 Darwin arm64 选择 mlx，其他环境保留 vllm；可显式选择 vllm/mlx，无跨后端静默回退。 |
| `mlx_memory_limit_gib` | `null` | MLX 分配指导值；自动取推荐工作集、物理/可用统一内存扣除 reserve 的最小值。手动值必须有限且不超该预算。 |
| `mlx_cache_limit_mib` | `256` | MLX 空闲分配器缓存，整数 0..65536；不是 prompt KV 容量。 |
| `mlx_prefill_step_size` | `512` | MLX prefill 分块，整数 1..8192；候选值，非实测最优。 |
| `mtp_nonblocking_confidence_copy` | `false` | 实验上游补丁开关；须开启 adaptive MTP、全 SM120、已安装精确匹配补丁的 vLLM；无 GPU 验收，默认不启用。 |

| 字段 | 默认值 | 含义与约束 |
|---|---|---|
| `host` | `"127.0.0.1"` | 公网关监听地址；后端固定监听 loopback。 |
| `port` | `6006` | 公网关端口，1..65535。 |
| `dashboard_port` | `8008` | 只读监控面板端口；与 API/后端端口分离，null 禁用。直接访问，不要求浏览器输入 API 密钥。 |
| `dashboard_host` | `127.0.0.1` | 面板监听 IP；云平台端口映射需要对外监听时可显式设为 `0.0.0.0`。 |
| `backend_port` | `8001` | 本地 vLLM 端口，不能与公网关相同。 |
| `dashboard_restart_limit` | `3` | 监控进程意外退出后的独立重启上限，0..10。耗尽后 API 继续运行。 |
| `backend_health_interval_seconds` | `5` | 就绪后后端健康检查间隔，(0,300] 秒。 |
| `backend_health_timeout_seconds` | `2` | 每次健康检查超时，(0,300] 秒。 |
| `backend_health_failures` | `3` | 连续失败次数达到此值触发有界恢复，1..10。 |
| `served_model_name` | `"budian"` | API 中的模型名；保留旧默认，serve 传模型时可自动改用传入名称。 |
| `system_prompt_enabled` | `true` | 默认注入 Oryn 宪法和每请求 UTC 时间；false 关闭，更改后需重启。显式旧配置保留原有设置。 |
| `system_prompt` | Oryn 宪法 | 服务端提示词模板，最多 32768 个 UTF-8 字节；`{{ORYN_CURRENT_UTC}}` 在每个请求中替换为当前 UTC 时间，缺少占位符时时间放在模板前。 |
| `api_compatibility` | `"compatible"` | compatible 默认兼容规范化；strict 检查原始支持字段。 |
| `verification_mode` | `"standard"` | standard 提示未验证；verified 要求环境与逐张量 evidence 匹配。 |
| `enable_auto_tool_choice` | `true` | 仅在找到/配置工具 parser 时打开自动工具选择。 |
| `tool_call_parser` | `"auto"` | auto 读取实际模板标记；null 关闭，或显式 parser 名。 |
| `reasoning_parser` | `"auto"` | auto 识别 think 标记；null 关闭，或显式 parser 名。 |
| `max_model_len` | `32768` | 总上下文上限 1..270336（Oryn 校验上限，当前未放开到 1M）。Qwen4 原生 1M；要把 1M 作为固定配置需先放开该上限（pending），当前可通过 `auto_fit_context`（argv `--max-model-len -1`）由上游按显存决定。首次 `serve` 还会参考模型声明上限。 |
| `auto_fit_context` | `false` | 新建 vLLM 配置默认开启。启动时由 vLLM 根据真实 KV 余量选择长度，保存的 `max_model_len` 作为上限。声明 profile（如 Qwen4）的 `max_model_len_auto` 只记录/报告 recipe 允许 auto-fit（`context_plan.engine_auto_fit_allowed`），argv 仍是 `-1`；旧配置保持固定。 |
| `max_num_seqs` | `4` | 序列并发容量 1..64；请求 n 按序列计费。 |
| `adaptive_admission` | `true` | 统一自适应准入；false 恢复旧静态立即拒绝路径，不热改引擎。 |
| `responses_fragment_buffering` | `true` | Responses 文本/工具参数按片段收集后合并，减少重复复制；false 恢复旧字符串累加，保留协议修复和大小保护。用 config set 切换，重启服务生效。 |
| `admission_queue_size` | `32` | 最多等待请求数，整数 0..1024；0 不排队。 |
| `admission_queue_timeout_seconds` | `30` | 等待预算 (0,3600] 秒，同时受请求总期限约束。 |
| `admission_token_budget` | `null` | null 使用生效的 max_model_len × 前端并发上限。显式值范围为 1..17301504，作为逻辑预约。 |
| `admission_token_counting` | `"auto"` | auto 短文本估计、长文本/工具尝试真实 tokenize；exact 对适用文本总尝试，estimate 避免往返。图片/Apple 最终由原后端处理。 |
| `admission_cooldown_seconds` | `5` | (0,300] 秒；限制调整频率，收缩快、恢复需连续低压窗口。 |
| `admission_metrics_stale_seconds` | `15` | (0,600] 秒；过期保留已收缩限额，不凭缺失指标恢复容量。 |
| `admission_kv_high_watermark` | `0.9` | 原生 KV pool 高水位，必须 low < high <=1。 |
| `admission_kv_low_watermark` | `0.65` | 原生 KV pool 低水位，必须 0<=low<high。 |
| `admission_target_ttft_seconds` | `5` | (0,3600] 秒；已观测到真实生成内容后的后端首 token EWMA 参考，不是性能保证。 |
| `admission_long_prompt_tokens` | `8192` | 长请求估计/实际输入分界，1..270336。图片采用保守预算。 |
| `admission_long_concurrency` | `1` | 同时接纳的长请求数，1..64，仍受总并发限制。 |
| `admission_aging_seconds` | `10` | (0,3600] 秒；达到后为最早请求保留下一次容量，防止长期饥饿。 |
| `admission_tokenize_timeout_seconds` | `2` | (0,30] 秒；文本精确计数失败回退明确标记的估计，不重复视觉处理。 |
| `mtp_cpu_cost_optimization` | `true` | 全 SM120 + 单步 adaptive MTP + 专项策略及精确源哈希时，绑定 CPU 单步累乘/总量复用优化；未知版本回退。不会开启实验 D2H。 |
| `tensor_parallel_size` | `1` | TP GPU 数量，正整数。 |
| `serving_mode` | `standard` | Standard 或 Ultra Fast；CLI `--mode standard/ultra`。见 [模式策略](standard-ultra.md)。 |
| `gpu_memory_utilization` | `null` | 自动采用 Standard 0.85 / Ultra 0.92；显式比例保持优先，启动还受实测 2GiB 余量约束。 |
| `admission_max_concurrency` | `null` | 前端准入上限，显式值须不超过引擎 max_num_seqs；自动值按 Standard/Ultra 确定，不热改引擎。 |
| `kv_cache_dtype` | `"auto"` | auto 对声明 profile 采用其 engine 默认（Qwen4 上游 recipe 的 `nvfp4`），否则随激活 dtype；bfloat16 显式 BF16；`fp8`/`fp8_e4m3` 需后端支持；Qwen4 上 `fp8_e5m2` 不进 argv（回落 `fp8`，reason `qwen4_qsa_rejects_fp8_e5m2`），预检与直接 worker 启动均以可操作错误阻断，`oryn service-plan` 同步在 `warnings`/`kv_dtype_policy` 中报告；`nvfp4` 仅对声明该默认的目标有意义，**只在 SM100 家族自动采用**，其他架构自动回落 `fp8` 并告警（显式请求保留 + warning），显式请求落在 QSA 不接受的几何（如 head_dim≠256）时预检阻断。 |
| `indexer_kv_dtype` | `null` | 稀疏 indexer cache dtype（Qwen4 声明 `fp8`）；null 用 profile 默认。以 `--attention-config.indexer_kv_dtype <值>` 两个 argv 项传给引擎。 |
| `trust_remote_code` | `null` | null 用 profile 默认（Qwen4=true，官方 tokenizer 参考实现需要）；true/false 显式强制 `--trust-remote-code` / 不加。 |
| `disable_flashinfer_autotune` | `null` | null 用 profile 默认（Qwen4=true）；true 时加 `--disable-flashinfer-autotune` 加快启动，代价是放弃最佳 prefill 调优。上游注册 `--enable-flashinfer-autotune`，`FlexibleArgumentParser` 的 `EnableDisableAction` 派生该 `--disable-` 别名（静态审计见 [升级差异 §6.4](vllm-upgrade-diff.md)）。 |
| `vllm_rust_frontend` | `null` | null 用 profile 声明环境（Qwen4 的 `VLLM_USE_RUST_FRONTEND=1`）；true/false 强制后端子进程环境，不改父进程。 |
| `retention` | `"zdr"` | zdr 不写请求内容；data_retention 显式写请求日志。旧 kv/logs_and_kv 别名仍可读，kv 按无请求日志策略。 |
| `kv_retention_enabled` | `true` | vLLM 内存前缀 KV 保留，与请求日志独立；ZDR 允许。`--no-kv-retention` 可关闭。Apple 后端仍不保留跨请求 KV。 |
| `cache_ttl_seconds` | `600` | 未启用 CPU KV 时的全局缓存周期 1..3600 秒；逐会话命中计时尚未实现。 |
| `cache_pressure_threshold` | `0.95` | vLLM KV pool gauge 清理阈值 (0,1]，与整卡显存压力不同。 |
| `api_key_env` | `"BUDIAN_API_KEY"` | 保存外部网关密钥的环境变量名；配置不保存实际密钥。 |
| `request_timeout_seconds` | `3600` | 后端 HTTP 超时，正整数秒；不是严格总生成墙钟时限。 |
| `max_body_bytes` | `33554432` | 请求体大小限制，至少 1024 字节。 |
| `max_output_tokens` | `4096` | 每条请求可设置的输出上限，正整数。 |
| `temperature` | `0.6` | 默认采样温度 0..2。 |
| `top_p` | `0.95` | 默认采样 top-p，(0,1]。 |
| `vision_enabled` | `false` | 默认关闭；启用仍需实际视觉权重。Apple 切换到 MLX-VLM，需 apple-vision 依赖；CLI --enable-vision；只接受内联图片。 |
| `vision_max_images` | `8` | 整个对话的图片出现次数，1..64；两后端校验，NVIDIA 同步为引擎 limit_mm_per_prompt。 |
| `vision_max_image_bytes` | `16777216` | 单图解码后的压缩文件字节上限，1..256MiB；两后端校验，仍受 max_body_bytes 限制。 |
| `vision_max_image_pixels` | `20000000` | Apple 单图像素，1..10亿；在调用 codec 前读尺寸检查。NVIDIA 仍由实际 vLLM processor 处理像素。 |
| `vision_max_total_pixels` | `40000000` | Apple 全请求像素，1..20亿；重复图按出现次数计入，超限前拒绝下一张解码。 |
| `vision_max_videos` | `4` | 整个对话的视频出现次数，1..64；仅 vLLM 路径，且须启用 `vision_enabled`。 |
| `vision_max_video_bytes` | `8388608` | 单段视频解码后的压缩容器字节上限，1..256MiB；只校验 Base64、MP4/WebM 容器头与预算，不解码帧。 |
| `vision_max_total_video_bytes` | `16777216` | 全请求视频解码字节预算，1..512MiB；重复视频按出现次数计入。 |
| `mtp_enabled` | `null` | 自动检查已审查模型族（Qwen3.5/Qwen3-Next/**Qwen4**）、声明层数、MTP 权重组和所装 vLLM 的加载器/AV 源码；不满足时说明原因并关闭。Qwen4 用 `mtp_num_hidden_layers`（回退 `mtp.num_hidden_layers`），实现为 `Qwen4ExpMTP`。`true`/`false` 保留显式覆盖，历史配置中的 false 不自动改写。 |
| `mtp_draft_tokens` | `null` | null 用声明 profile 的默认（Qwen4 recipe=3；其他模型回退 1）；显式值 1..8。是上限，不是最佳长度或每步固定预算。 |
| `mtp_index_share` | `null` | null 用声明 profile 的默认（Qwen4 recipe=true）；写入 `speculative_config.index_share_for_mtp_iteration`，仅 Qwen4 族使用。 |
| `mtp_adaptive_verification` | `true` | 开启 MTP 后默认启用上游 AV；false 保留固定路径。**Qwen4 为族级默认关**（`adaptive_disabled=qsa_pending_verification`）：即使配置为 true 也不会给 Qwen4 打开 AV，实机验证前不启用。 |
| `mtp_profile_context_len` | `null` | null 使用合法继承值或 min(8192,max_model_len)；显式值须在总上下文内。 |
| `cpu_kv_cache_gib` | `0` | 0 关闭、null 自动预算、正数固定 GiB；最低有效池为 1GiB。ZDR 允许原生 CPU 池，但要求 RAM-backed shm，拒绝磁盘回退。 |
| `host_ram_reserve_gib` | `null` | 自动采用 Standard 8GiB / Ultra 4GiB；显式值优先，用于主机资源预算和压力检查。 |
| `gpu_kv_cycle_seconds` | `600` | CPU KV 模式下全局 GPU 清理周期，1..3600 秒。 |
| `host_kv_cycle_seconds` | `1800` | CPU KV 模式下全局整代清理周期，至少 GPU 周期，最多 3600 秒。 |
| `evidence_path` | `"evidence.json"` | 验收记录路径；人工 passed 不是独立测量证明。 |
| `state_dir` | `".budian"` | 服务身份、状态及可选日志目录；不应放入 Git。 |
| `safety_url` | `null` | 已退役；不得填写分类 API URL。 |
| `safety_timeout_seconds` | `0.25` | 本地决策等待总预算 (0,60] 秒；含排队与计算等待。 |
| `safety_timeout_action` | `"allow"` | allow 默认未完成放行；reject 可选择返回 504。 |
| `cache_reset_timeout_seconds` | `10` | 单次缓存 reset HTTP 超时 (0,60] 秒。 |
| `load_timeout_seconds` | `1800` | 后端加载等待 1..7200 秒。 |
| `shutdown_timeout_seconds` | `30` | 停止时的等待预算 1..120 秒，之后清理进程组。 |
| `backend_restart_limit` | `3` | vLLM 子进程意外退出时最多重启次数，0 禁用；同一服务生命周期内累计，指数退避。启动超时、配置错误、MLX 健康故障和用户停止不自动重试；请求不会重放。 |
| `performance_log_interval_seconds` | `30` | 写入无内容性能汇总的周期；0 关闭，最大 3600 秒。ZDR 允许该统计日志，独立于请求日志。 |
| `performance_profile` | `"auto"` | auto / portable / ada / blackwell_sm100 / blackwell_sm120；Ada auto 走 portable。 |
| `rtx_architecture_optimization` | `true` | 开启合适 SM120 budian_mx 层的专项选择；portable 时关闭。 |
| `activation_dtype` | `"bfloat16"` | 激活 dtype，bfloat16/auto/half/float32；不是整模型权重精度开关。 |
| `cuda_runtime_ceiling` | `"13.0"` | SM120 的 PyTorch CUDA 运行时上限；默认保守解释 CUDA≤13 为 13.0，补丁版本按同一主/小版本处理；显式 `13.x` 允许整个 13 系列。其他架构不新增此门禁。 |
| `chunked_prefill` | `null` | null 沿用自动候选/上游；可显式 bool。 |
| `max_num_batched_tokens` | `null` | null 自动；显式 1..131072，须覆盖序列数和相应 prefill 条件。 |
| `enforce_eager` | `null` | null 自动；true 不能与 adaptive MTP 同时启用。 |
| `cudagraph_capture_sizes` | `null` | null 自动；或排序、唯一的正整数列表；eager 时不传。 |
| `attention_backend` | `null` | null 沿用上游；显式 backend 必须实际支持。**Qwen4 会忽略该值**（QSA 在模型内部绑定 backend，不进入 argv，`optimization-plan` 里记 `attention_backend_ignored`）。 |
| `moe_backend` | `"auto"` | auto 默认；显式覆盖不会被本项目专项选择擅自替换。 |
| `safety_backend` | `"disabled"` | disabled / decider_08；OpenJEV 已移除，旧值 `openjev_06` 显式报错。 |
| `safety_model_path` | `"models/decision/待配置"` | 独立决策模型目录；默认占位，不是主模型地址。 |
| `safety_base_path` | `"models/decision/qwen3-0.6b"` | 旧配置兼容字段，当前不使用。 |
| `safety_device` | `"cpu"` | cpu 或 cuda:<逻辑索引>，与主模型资源分配独立核对。 |
| `safety_max_state_tokens` | `2048` | 决策输入预算 1..32768；超出不偷偷截断，按未完成处理。 |
| `safety_deny_threshold` | `0.8` | 拒绝概率阈值 [0.5,1]；不能用阈值替代准确率评测。 |

## 常见组合

```bash
# BF16 KV：默认激活保持 BF16；不表示使用全 BF16 权重
oryn config set activation_dtype bfloat16
oryn config set kv_cache_dtype bfloat16
# FP8 KV：需分别完成缩放和质量验收
oryn config set kv_cache_dtype fp8
# 默认 MTP AV 需要 CUDA Graph；关闭 AV 可保留固定路径
oryn config set mtp_enabled true
oryn mtp-plan
# GPU + RAM KV：显式选择留存；先检查 /dev/shm、RAM 和模型支持
oryn config set retention kv
oryn config set cpu_kv_cache_gib null
oryn host-kv-plan
# Qwen4：查看声明 profile/引擎支持；auto_fit 传 -1，由引擎按显存决定长度
oryn config set repository.repo_id Qwen/Qwen4-35B-A3B-FP8
oryn config set auto_fit_context true
oryn profile
# 显式要求 NVFP4 KV（仅 SM100 自动；其他架构回落 fp8 并告警，sm120 会被上游拒绝）
oryn config set kv_cache_dtype nvfp4
```

这些命令只配置/规划；不代替 GPU 或模型验收。CPU KV 池预分配，不能在线缩放；内存压力持续时应停止并减小池重启。GPU 10 分钟和 CPU 30 分钟是全局代次，不是每会话空闲倒计时，也不承诺保留 30 份 128K。

`/health` 是 readiness：后端不可达、资源保护未通过或缓存清理待完成时返回 503。并发/排空导致的新请求超限返回 429；清理失败返回 503 并等待重试，失败不会延长缓存期限或提前换盐。

完整步骤见 [安装与运行](getting-started.md)，各功能验收边界见 [文档索引](README.md)。

## 自适应与恢复补充

配置总字段以 Config/Repository 为准，所有新增项见上表。`max_model_len` 包含输入和输出，校验上限 270336（`CONTEXT_LIMIT=264*1024`，与代码一致；Qwen4 原生 1M 的固定配置受限，见上表）；实际模型限制仍优先。`request_timeout_seconds` 为 1..86400，`max_output_tokens` 为 1..131072，`max_body_bytes` 为 1024..1073741824，`tensor_parallel_size` 为 1..1024；容量与硬件实际支持仍需预检。超大 JSON 整数在保存前拒绝，避免转换成 deadline 时溢出。

CLI 可覆盖 `--adaptive-admission` / `--no-adaptive-admission`、`--admission-queue-size`、`--admission-queue-timeout-seconds`、`--admission-token-budget`、`--admission-long-prompt-tokens`、`--admission-long-concurrency` 和 `--mtp-cpu-cost-optimization` / `--no-mtp-cpu-cost-optimization`；其他字段可用 config set。手动配置优先，运行中的引擎不热改参数，需重启采用新配置。

`oryn admission-plan` 展示策略；鉴权 GET /v1/oryn/status 和 /metrics 查看在内存中的数值状态。`oryn restore-ready-config --output recovered.json` 从最近就绪记录输出新文件，不覆盖、不重启，也不声称该配置质量或性能已验收。完整语义见 [自适应服务](adaptive-serving.md)。

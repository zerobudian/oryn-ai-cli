# Standard 与 Ultra：最大调度优化模式

[中文](standard-ultra.md) | [English](standard-ultra.en.md)

`oryn serve /path/to/model --mode standard` 或 `--mode ultra` 选择服务模式。Ultra 是当前重点模式，定位为**最大调度优化 + 自研优化组合**：在安全边界内尽可能用满引擎并发和显存，并叠加项目自研的准入、KV 生命周期、内核选择与 MTP 策略。

Ultra 不是单一参数预设，也不修改 vLLM CUDA 内核。它改变的是网关准入与资源策略；vLLM 仍负责连续批处理、CUDA Graph 和实际执行。模式与 Ada/Blackwell 架构策略独立，不代表切换模型、重排权重或热改引擎参数。

## 优化范围

| 层 | Ultra 的做法 |
|---|---|
| 调度 | 前端准入拉到引擎上限；2 个连续低压窗口即可扩容；按队列有界扩容（最多上限的 1/8）；有真实余量时更快恢复 |
| 资源 | GPU 启动利用率目标 0.92；主机内存预留 4GiB；压力阈值 5% |
| KV 生命周期 | 共享 session-KV observe spec、CPU KV 预算与原生 LRU；不改变 vLLM 的 KV 计算内核 |
| 内核与 MTP | 共享架构门控内核选择；hybrid/GDN 模型 MTP 固定深度，避免自适应验证崩溃 |
| 接入与留存 | 网关统一管理 cache_salt、路由、priority 和模板；ZDR／留存边界不因模式改变 |

自研部分集中在网关调度（自适应准入、公平队列、429、长 prefill 限额）、KV 生命周期（out-of-tree `SessionKVOffloadingSpec`、CPU KV 预算）、内核选择策略、MTP 计划和验收工具；上游 vLLM CUDA kernel 保持未修改。Ultra 的收益必须在目标模型与 GPU 上实测，配置与标签本身不是性能证明。

## 目标组合与优先顺序

Ultra 的目标模型组合为 **FP4 或 INT4 权重 + FP8 KV**；FP8 权重只保留兼容，不属于新目标。

- `kv_cache_dtype=fp8` 会作为 `--kv-cache-dtype fp8` 传给 vLLM；FP8 KV 与权重 FP8 是两件事。
- 当前只有 NVFP4 + BF16 KV 的 5090 首轮数据；FP4/INT4 + FP8 KV 的加载、数值、容量和 Ultra 准入均未验收。
- 复验顺序：先证明 FP8 KV 可加载且数值可接受，再比较 Ultra/Standard 的 TTFT 与吞吐；不能先宣称 Ultra 收益。

## 模式参数

| 自动值 | Standard | Ultra |
|---|---|---|
| GPU 启动利用率目标 | 0.85 | 0.92 |
| 主机内存预留目标 | 8GiB | 4GiB |
| 前端准入上限 | 引擎上限 >=16 时取 75%，小规模保留原上限 | 引擎已配置上限 |
| 扩容所需连续低压采样窗口 | 3 | 2 |
| 多请求、持续余量时的扩容步长 | 1 | 按队列需求有界增加，最多引擎/准入上限的 1/8 |
| 余量压力阈值 | 10% | 5% |

`gpu_memory_utilization=null` 与 `host_ram_reserve_gib=null` 表示跟随模式；旧配置中显式保存的比例和内存余量保持有效，不会因切换模式而被覆盖。显存预算另外受实测启动余量约束，至少保留 2GiB 的目标；CPU KV 模式还有自身的 RAM/cgroup/shm 上限。它们无法防止外部进程竞争或所有 OOM。Ultra 不设置软件功耗上限，也不调用 nvidia-smi 修改功耗限制。

`admission_max_concurrency` 可显式覆盖模式的前端准入上限，但不得超过引擎 `max_num_seqs`。例如引擎 32：Standard 自动前端上限为 24，Ultra 为 32。需要 Standard 也允许 32 时显式设置该字段。超过前端配置预算的请求会收到可解释的 429；`--no-adaptive-admission` 恢复静态引擎上限路径。

运行时策略以真实的在途和排队请求数决定：无请求为 idle，一个请求为 latency，多个为 throughput；一个请求带多个 n 输出序列仍算一个请求，其 sequence/token 成本分别预约。第一条请求不等待凑批。单个慢请求的 TTFT 不会被误判为多请求拥塞而收缩后续并发；多请求时沿用公平排队、长 prefill 限额、迟滞和压力收缩，Ultra 在有真实新鲜余量和积压时更快恢复。状态显示 actual requests、active sequences、工作目标、前端上限、引擎上限和资源策略。

这些运行时变化作用于网关准入；vLLM 内部连续批处理、CUDA Graph 选择和原生 Adaptive Verification 继续负责实际执行。没有安全接口的启动参数不会被热修改。不能将工作目标标签理解成已经实测达到单请求最低延迟或多请求最大吞吐，仍需目标模型/GPU 的配对测试。

`oryn admission-plan` 和 `GET /v1/oryn/status` 的 `admission_recovery` 显示实际使用的低压采样窗口数和每步恢复名额上限。两种模式使用同一套架构适配和基础优化。后续内核调度候选应分别测量单请求首 token 延迟和饱和负载吞吐，在目标硬件上验证收益后再采用。

Ultra 禁止启用安全器。OpenJEV 已移除；Standard 的可选 decider 默认关闭。ZDR 和留存边界按各自功能的验收状态实施，不因选择模式而声称未实现的缓存策略可用。

## Ada INT4 入口

对于自动策略，只有实际模型配置明确声明 AWQ/GPTQ 且 bits=4，Ada 才进入专项调度候选；其他格式继续保留上游兼容路径。不会因为“INT4”标签直接强制 Marlin，也不把 FP4/INT4 的编码、scale、zero-point 或 packing 混用。锁定 vLLM 的 auto_awq/auto_gptq 通过 mixed-precision 分发器检查真实层和 kernel 条件，实际是否选择 Marlin 由上游决定；这些候选没有 GPU 性能认证。

INT4 在这里指权重编码，并不等于每个 GEMM 都使用整数 Tensor Core 指令；W4A16 可能由高精度激活与解包后的权重计算。实际算子、packing 和收益都须用目标设备验证。示例 `examples/ultra-4090-int4.json` 将并发上限设为 32、上下文起点设为 32K，预留空模型路径；需填写真实的 INT4/MTP 检查点后再启动，示例不是容量或吞吐承诺。

MX 转换器不支持 AWQ/GPTQ packed 源格式，因此拒绝对这类产物生成或执行 MX 配方，避免 `.qweight` 被当作普通整数张量保留而丢失量化元数据。应使用原生加载，或从受支持的高精度/FP8 基座重新导出目标量化产物；这里不会自动替换模型。

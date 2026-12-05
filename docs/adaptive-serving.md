# 自适应服务与稳定性

> **当前目标模型：Qwen4-35B-A3B（2026-12-05）**。事实：`model_type=qwen4_moe`（text 侧 `qwen4_moe_text`），40 层 hybrid —— **30×Gated DeltaNet 线性注意力 + 10×Qwen Sparse Attention（QSA，每 4 层 1 个 full attention）**；256 experts / top-8 + 1 shared；原生 **1,048,576** 上下文；**1 层 MTP**（`mtp_num_hidden_layers=1`，官方推荐 `method=mtp` + `num_speculative_tokens=3` + `index_share_for_mtp_iteration=true`）。权重：BF16 共 105.84 GiB（GPU 常驻 72.7 GB + host n-gram 表 41 GB）/ 官方 FP8 共 60.2 GB（GPU 39.7 GB + host 20.5 GB）。数字与来源见 [Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)。**本文中旧模型（27B/FP8 时期）的数字与结论只作历史记录，未实测项一律 `pending_verification`。**

默认开启一个统一准入控制器，管理并发、逻辑 token 预约、有限队列和重试提示。实际计算、KV 块引用与回收仍由后端负责。原始 vLLM 源码、其他显卡路径和 NVIDIA 四组权重/KV 验收范围保留；NVFP4 不纳入测试。


## 当前规则：Qwen4-35B-A3B 下的自适应机制（2026-12-05）

以上准入/队列/期限机制保持有效，但 Qwen4 目标改变了资源账本与两个开关的默认行为。历史段落保留原文，本节是当前规则：

- **KV 预算不再只乘 token**：Qwen4 是 hybrid 模型，30 个 GDN 层的线性状态与 1 个 PLE `short_conv` 状态作为 `MambaSpec` **占用同一个 KV 池**（源码：`vllm/models/qwen4_exp/nvidia/model.py:1006-1030` 返回 GDN + PLE 两个 MambaSpec；`vllm/v1/kv_cache_interface.py:549-575` 里 `MambaSpec.state_content_size_bytes` 计入池容量）。按 Qwen4 配置实算：**每并发序列 ≈61.5 MiB（不开 MTP）/ ≈63.0 MiB（MTP=3）**（GDN conv bf16 + ssm float32 各 30 份、PLE conv 1 份；源码级推算见 [四卡硬件矩阵](qwen4-hardware-matrix.md) §1.3）。准入的 `max_model_len × max_num_seqs` 只是逻辑 token 预算，物理上必须再按每序列状态扣显存，否则高估上下文/并发。
- **KV 每 token 字节**：Qwen4 只有 10 个 full-attention 层（`num_kv_heads=2`、`head_dim=256`），BF16 KV = **20,480 B/token**、FP8 = 10,240 B/token、NVFP4 = 5,760 B/token。16K/64K/256K/1M 分别对应 BF16 0.31/1.25/5.0/20.0 GiB、FP8 0.16/0.63/2.5/10.0 GiB。
- **KV dtype 按硬件，而不是全局默认**：只有 **SM100 family** 才允许把 Qwen4 的 NVFP4 KV 作为自动项；**sm89（Ada 4080/4090）** 与 **sm120（5090 / RTX PRO 6000 Blackwell）** 回落 **fp8**。sm120 在 Qwen4 上**不能**用 NVFP4 KV（QSA 门禁 `qsa.py:443-451` 要求 `cap.major ∈ (8,9,10)`）。因此本仓库旧的"Blackwell 优先 NVFP4"策略在 sm120 + Qwen4 组合上必须显式回落。
- **native adaptive verification：模型级无条件关闭**，原因标记 **`qsa_pending_verification`**。通用 AV 文档支持 MTP 类 drafter，但 Qwen4 的 QSA metadata builder 只有 `UNIFORM_BATCH` cudagraph 且未覆盖变长 decode cudagraph 接口，QSA 组合未实机验证；因此默认 `mtp_adaptive_verification=false` 的族级覆盖，**不要**把本条理解为"已测得 AV 收益"。
- **MTP 固定 3 drafts + index share**：官方 recipe 为 `{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`；`index_share=true` 时上游 `use_multi_module_mtp()=False`（单模块多步）。MTP 仍提供接受率诊断，但本机未实测，不能据此宣称加速。
- **264K 硬上限是历史目标**：Qwen4 原生 1M，但 Oryn 当前 `docs/adaptive-serving.md` 的 264K 硬上限（见下节原文）尚未迁移；在放开之前，1M 能力只在引擎侧存在，网关仍按 264K 预算。放开需要单独变更与实机验证（`pending_verification`）。
- **CPU KV/offload**：若启用，必须能覆盖 MambaSpec 状态（GDN + PLE short_conv），且新 vLLM 快照的 offload 协议已变（`prepare_store(trigger=)`、`commit_hits`、`on_step_end`），见 [逐会话 KV 生命周期](session-kv-lifecycle.md) 与 [Blackwell host KV](blackwell-host-kv.md)。
- **OS 级阈值**（KV 池 90%、2GiB/10% 空闲、host 预留等）公式保留，但 **Qwen4 的实测余量未复测**，参数一律 `pending_verification`；不要沿用 27B 时期的"已测得 128K/c18"结论。

## 用户会看到什么

- 短请求可利用剩余容量；长请求减少同时进入的数量。等待达到老化时间后，最早请求保留下一次容量，避免一直被短请求插队。
- 原生 KV 池达到 90% 或后端等待明显增加时，经过冷却收缩准入；连续三个低占用窗口且已测首 token 延迟允许时，逐步恢复。使用高低水位和过期信号保护，不每个请求重新猜“最佳参数”。
- 读取 body 前先做入口容量检查，默认最多 max_num_seqs + admission_queue_size 个完整 HTTP 请求，覆盖 body 读取和慢客户端响应发送；满时不读取另一个大 body，返回 ingress_capacity 的 429。入口和队列都是每个网关进程的限制，不是跨进程/集群配额。
- 队列默认最多 32 个等待请求，默认等待 30 秒；接纳后仍受请求总时限约束。满队列/超时返回 429、稳定错误码和动态 `Retry-After`（1..60 秒），不无限积压。
- 输入、排队、后端响应和流式传输都受到请求总期限约束。请求成功、失败、取消分别记账，释放恰好一次；流中出错明确输出错误，不伪造正常完成。连接断开时无法保证向客户端送达结果，但会取消并清理。
- 上下文有效范围内的请求保留完整输入。当前负载超过容量时排队或返回可重试错误。参数或上下文超限为 400，后端失败按 5xx 处理。

## 264K 上下文和 token 预约

> 历史记录（27B/264K 时期）：以下 264K 硬上限与命令保留原样；当前 Qwen4 原生 1M，迁移尚未实施（见上节）。

项目硬上限为 **264K（270336 token，按 K = 1024 计）**。预算包含历史、模板、工具定义、视觉展开及输出预留。模型原有的位置编码与请求内容保持原样。

新建 vLLM 配置默认启用 `auto_fit_context`。启动时复用 vLLM 的 `--max-model-len -1`，按加载权重后的实际 KV 余量确定可用长度。模型支持完整目标且显存足够时，保留目标。模型或显存限制更低时，网关采用引擎报告的值。如果引擎可用长度超过配置目标，Oryn 会在 API 就绪前停止第一次加载的后端，按目标以固定长度重新启动一次。`oryn status` 显示目标和生效值，API 的 `/v1/models` 和 `/v1/oryn/status` 显示生效值。vLLM 版本须支持 `-1` 并在私有 `/v1/models` 返回 `max_model_len`。

`oryn serve ... --max-model-len 270336 --auto-fit-context` 可为既有配置开启。只传 `--max-model-len` 选择固定长度，旧配置也默认保留固定长度。MLX 使用固定长度。

vLLM 启动时的 `max_model_len` 与 `max_num_seqs` 保持固定。控制器只调整前端准入、总 token 预约和长请求并发，不假装热改引擎或靠缩短配置释放已分配显存。一次合法的大 `n` 或长请求，在新鲜指标确知低压且没有其他请求运行时，可以使用硬上限内的独立预约；高压或指标陈旧时继续等待/返回 429，物理资源保护优先。

默认 `admission_token_counting=auto`：短文本使用 UTF-8/模板开销估计，超过配置上下文约四分之一的估计值或带工具时尝试私有后端 `/tokenize`，包括真实模板与工具定义。`exact` 对适用文本总是尝试真实计数，`estimate` 避免额外往返。接口不可用/超时回退估计并在响应头 `X-Oryn-Token-Budget` 标记。指定工具选择可能改变模板而 tokenize 接口缺少对应字段，因此也不冒充精确计数。

Apple 和图片请求不为准入重复运行 processor/encoder。图片先预约整个配置上下文的逻辑预算，实际展开由原后端校验；Apple 文本最终使用已加载 tokenizer。**估计值不能用于断言输入永久超限**。真实计数超限返回 `context_length_exceeded`；用户未提供输出长度时，只有可知精确剩余量才缩小默认输出。显式输出不由控制器缩短，仍受服务器 `max_output_tokens` 限制。

默认总逻辑预算是 `max_model_len × max_num_seqs`，可手工限制。它不是实际 KV 字节、可用显存或某架构状态容量；混合/线性注意力、MoE workspace、MTP、视觉和共享前缀均由实际后端计算。预约账本无法阻止外部进程抢显存，不能保证物理 OOM 永不发生。

## KV 与资源压力

新增联动使用真实 vLLM KV pool gauge，并在 NVIDIA 上尝试周期 GPU/RAM 余量检查。显存预留目标沿用至少 2GiB 和 10% 空闲门槛，主机保留 `host_ram_reserve_gib`。必须启用的 CPU KV 池在遥测失败时继续阻断；普通自适应模式首次无设备遥测时保持原限制并明确显示信号不可用，之后不擅自撤销已触发的资源阻断。

单纯 KV 池高占用时，默认模式收缩准入并让原生零引用块 LRU 负责回收，避免重复全清热前缀；显式关闭自适应保留旧静态压力清理路径。物理资源压力、TTL/分层周期在安全空闲时调用原生 reset，失败不确认成功；持续压力清理有冷却。不会删除活动引用或直接改 allocator 指针。

CPU offload 仅在显式选择非 ZDR 留存、原生 connector 可用、RAM/cgroup/shm 预算足够时开启。ZDR 默认不保留跨请求 prefix/CPU KV、图片/特征；这里没有新增内容缓存。现有 GPU 600 秒/host 1800 秒仍是全局整代周期，**不是逐会话最近使用 TTL 或完整 decode 快照**。没有支持的选择性驱逐 RPC，就不伪造逐会话热迁移；也不承诺能放下 30 份 128K。

## 状态与使用

```bash
oryn admission-plan
oryn serve /path/to/model --max-model-len 270336 --auto-fit-context --max-num-seqs 4 \
  --admission-queue-size 32 --admission-queue-timeout-seconds 30
oryn status

# 恢复旧静态准入行为；同样可以 config set adaptive_admission false
oryn serve /path/to/model --no-adaptive-admission
# GPU/CPU 开销更保守的候选覆盖
oryn config set admission_token_counting estimate
oryn config set admission_token_budget 131072
```

`GET /v1/oryn/status` 与 `GET /metrics` 使用同一 API key。状态包含动态/硬并发、队列、预约 token、预算、上下文硬上限、信号时效、收缩/恢复原因、MTP 接受率诊断及缓存计数。最后 128 条控制决策只保存内存里的数值和固定原因，不含用户文本、图片、token 序列、身份或内容哈希；ZDR 不落盘。

`Retry-After` 是根据近期成功请求的服务时间、在途与等待量计算的有界提示，不承诺届时必有容量。客户端可以指数退避加抖动；服务器不偷偷重放流式或工具调用。

## MTP、回退与最近就绪配置

> 历史记录（27B 时期）：以下 AV/CPU 补丁/接受率描述保留原样。当前 Qwen4 规则是 **AV 模型级关闭（`qsa_pending_verification`）+ MTP 固定 3 drafts + index_share**，27B 的费用曲线结论不能沿用。

原生 adaptive verification 已有测得 draft/verify 费用曲线。本轮读取原生 drafted/accepted 累计指标的增量，只能说明接受率，不能证明加速。仅接受同一标签的一组单引擎序列；缺失、多引擎、标签不匹配、异常或陈旧数据会清除旧基线并显示未知/过期，计数重置和没有新草稿也不会沿用旧接受率。静态准入模式仍可展示此诊断。锁定上游没有提供安全的逐请求网关热调接口，因此不新增假的 MTP 热开关。

新增 [CPU 上游优化](../upstream/patches/README.md)：单步概率不再做多余累乘，复用已算出的非草稿 token 总量。默认只在全 SM120、adaptive MTP、draft 上限为 1、专项优化开启且上游源哈希匹配时绑定对应 CPU 方法；多步、其他设备或未知版本走原方法。多步 CPU 对照有波动，不把同一候选无条件推广。可以 `--no-mtp-cpu-cost-optimization` 关闭。它不修改 CUDA kernel、采样概率、权重格式或安装文件，CPU 测量不代表 GPU 加速。

服务首次就绪时保存 owner-only `state_dir/last-ready.json`，绑定配置 SHA256 和当时执行/设备信息，不保存 API key 值。仅说明后端完成加载、网关已绑定，不代表权重内容独立复验、质量通过或配置性能最佳。相同阶段不再每秒重写状态文件；watchdog 出错会退出服务，不能悄悄失去监视。

```bash
oryn restore-ready-config --output recovered.json
oryn --config recovered.json preflight
```

恢复输出必须是新文件，不覆盖现有文件，不自动重启或换权重。人工核对后按正常启动流程使用。未知 kernel、shape 或依赖在执行前回退；已打包权重、部分输出或污染 CUDA 实例不能当作安全热切换对象。

## 可复现验测

```bash
python tools/replay_admission.py --output replay.json
python tools/benchmark_av_cpu.py --upstream /path/to/pinned/vllm --output av-cpu.json
```

回放只接受有界数值字段，默认生成合成到达、长短请求时长与 KV 压力；比较固定预算有限队列和自适应策略，核对所有到达都有成功/拒绝/超时结果以及预约归零。模拟等待和完成量不代表模型速度；实际记录的 CPU wall 也包含回放器开销。更保守策略可能返回更多 429，不能将“未丢请求”说成所有请求生成成功。

本轮 CPU 回归与真实库随机小模型 forward、源接口、扫描、包安装结果见 [审查报告](review-0.6.0.md)。没有真实 Oryn、GPU 或 Apple Metal，128K、四组实际权重/KV、质量、MTP 收益及硬件稳定性仍待独立验收。

关闭 adaptive_admission 会恢复旧静态准入，同时关闭本轮入口门禁、有限排队和自适应计数；每请求 body 上限仍保留。默认入口数量有界，不保证任意手工 body/队列上限、任意网络洪水或外部资源抢占下永不 OOM。

响应写入同样受剩余请求期限约束，保留至多约 100ms 的错误发送窗口；客户端无法接收时终止连接。流式响应无论正常结束、发送失败或取消，都会显式关闭生成器，再释放资源。示例 [adaptive-autodl.json](../examples/adaptive-autodl.json) 的模型路径留空，128K/FP8 KV 必须按真实模型和显存验证后采用。

## 事实来源与待办

- 数字来源：[Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)（源码级推算，本机无 GPU）。
- `pending_verification`：Qwen4 的 KV 水位阈值、每序列状态实测值、AV 是否可在 QSA 上启用、1M 上下文放开后的准入行为、sm89/sm120 的 fp8 KV 实际吞吐。

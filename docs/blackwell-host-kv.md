# Oryn 35B A3B：Blackwell 与 CPU KV（2026-10-30）

> **当前目标模型：Qwen4-35B-A3B（2026-12-05）**。事实：`model_type=qwen4_moe`（text 侧 `qwen4_moe_text`），40 层 hybrid —— **30×Gated DeltaNet 线性注意力 + 10×Qwen Sparse Attention（QSA，每 4 层 1 个 full attention）**；256 experts / top-8 + 1 shared；原生 **1,048,576** 上下文；**1 层 MTP**（`mtp_num_hidden_layers=1`）。权重：BF16 105.84 GiB（GPU 72.7 GB + host n-gram 41 GB）/ 官方 FP8 60.2 GB（GPU 39.7 GB + host 20.5 GB）。来源见 [Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)。**旧模型数字只作历史，未实测项一律 `pending_verification`。**

> 本文是 2026-10-30 的历史方案。当前目标已改为 27B FP4/INT4；新版 ZDR 允许 RAM/GPU KV，见 [新版规则与未实现项](zdr-memory-kv.md)。下文旧精度矩阵和 ZDR 禁止 CPU KV 的表述不再作为当前要求。

当前推荐 RTX 4090、RTX 5090（32GB）或 RTX PRO 6000 Blackwell。4090 对应 INT4，Blackwell 对应 FP4。Ada 仅在确认 AWQ／GPTQ INT4 后选用专项调度候选，其余自动使用 portable 上游路径。内核、质量和性能以实际模型和设备验证为准。

模型路线：官方 Qwen FP8 基座、BF16 LoRA；先 Q/K/V/O、FFN，最后 MTP。发行权重目标为 FP8 与 FP4，不发行完整 BF16 模型版；BF16 仍保留用于 LoRA、敏感层、激活或 KV。不能删除这些 BF16 数学路径。FP4 QAT 产物究竟是 MXFP4、NVFP4 或其他 scale/packing 必须按最终权重确认，不靠文件名转换。训练、视觉/长上下文验收及公网试用属于用户/zcode 后续工作，当前没有真实模型 URL。

0.3.11 按最新要求优先推荐 NVFP4，标准 FP4／MXFP4 为回退选项；NVFP4 仍未测试，不扩大下文四组验收范围。回退使用独立检查点，不自动重新量化或混用格式。


## 当前规则：Qwen4-35B-A3B 的 host KV / offload（2026-12-05）

下文 2026-10-30 方案（OffloadingConnector、全局分层周期、四轮验收矩阵）保留为**历史记录（27B/FP4 时期）**。若把 host KV 用于 Qwen4，必须补齐以下事实：

- **offload 对象不再只有 attention KV**：Qwen4 的 30 个 GDN 层与 1 个 PLE `short_conv` 层通过 **MambaSpec** 参与 hybrid KV 池分配（`vllm/models/qwen4_exp/nvidia/model.py:1006-1030`；`vllm/v1/kv_cache_interface.py:549-575`）。每并发序列状态 ≈**61.5 MiB（无 MTP）/≈63.0 MiB（MTP=3）**，其中 ssm 为 float32（HF `mamba_ssm_dtype`，`models/config.py:1586-1603`）、conv 为 bf16、PLE short_conv 为 bf16 且 `tp_replicated=True`。`evict_blocks` 只覆盖 attention 块；Mamba 状态的生命周期必须单独表达，不能把「释放了 GPU KV 块」当成「会话状态已回收」。
- **新 vLLM 快照的 offload 协议变化**（`ecd1e125` → `1c6a23c`）：`prepare_store(…, trigger=…)` 新增 trigger；调度器不再直接调用 `manager.complete_load/complete_store`，改为 `commit_hits` + `manager.on_step_end(StepEndContext)` 收尾（证据见 [vLLM 升级差异](vllm-upgrade-diff.md) §3、§5）。Oryn 现有 `SessionAwareManager` 的纯委托包装在此协议下会静默失准，必须先升级（`complete_store` 新签名要求 `trigger=`/`success=`）。
- **host RAM 要求（含 n-gram 表）**：Qwen4 的 20B n-gram/PLE 表默认放 host：FP8 变体 **20.5 GB**、BF16 变体 **41 GB**；再加运行时余量。四卡（4080 32GB / 4090 48GB / 5090 32GB / RTX PRO 6000 96GB）的 host RAM 都不能低于「n-gram 表 + 数 GiB 余量」；32GB 机器内存的 AutoDL 实例需要显式核对。
- **GPU 侧可行性**：5090 32GB 官方 FP8 权重装不下（37.0 GiB > 29.8 GiB），必须 4-bit 或换卡；sm120 不能把 Qwen4 NVFP4 KV 当作回载目标（`qsa.py:443-451` 拒绝 major=12），host KV 的 GPU 端 KV dtype 只能是 bf16/fp8。详见 [四卡硬件矩阵](qwen4-hardware-matrix.md)。
- **MTP**：官方推荐 3 drafts + `index_share_for_mtp_iteration=true`；native adaptive verification 在 Qwen4 上关闭（reason `qsa_pending_verification`），旧文档的「AV 默认开启对照」不适用于 Qwen4。

## 已编码：原生 CPU KV 缓存池

本轮接入 vLLM OffloadingConnector，真正传入 CPU 池容量与 LRU/offload_prompt_only=false；上游执行块传输和命中回载。本轮没有 GPU，尚未证明该路径在私有混合状态架构/MTP/量化组合上运行成功。

```bash
oryn config set retention kv
oryn config set cpu_kv_cache_gib null  # 自动预算；0 为关闭，正数为固定 GiB
oryn host-kv-plan
oryn start
```

verified 模式需显式固定 CPU 池容量，以绑定验收证据；standard 可自动预算。

预算取 cgroup v1/v2/主机实际内存约束、MemAvailable、/dev/shm 的最小可用容量：最多总 RAM 的一半，保留默认 8 GiB 主机余量，使用最多 80% 空闲 shm。低于 1 GiB 或固定值超限直接报错。原生 CPU 池使用 shm，不将 30+50GB 本地磁盘当成 RAM；容器 shm 太小须单独扩容。本轮不启用磁盘 KV 层。

开启后启动 GPU 利用率上限同时受用户设定、90% 总显存、实际可用显存减 2 GiB 约束。后台循环每轮间隔最多 5 秒再采样 GPU/RAM；探测、指标读取及清理耗时另计，不是每 5 秒完成一次的硬时限。低于 2 GiB 空闲、GPU 使用超过 90%、主机可用内存低于余量/10% 或监测失败时关闭新请求准入并返回 429。空闲后清理本地与 connector 缓存，不等 TTL。上游 LRU 正常处理池内逐块容量驱逐。

这是启动预算加周期性准入保护，不是系统级显存硬配额；外部进程仍可能在两次检查间分配显存，不能保证永不 OOM。CPU 池是启动预分配，逻辑驱逐不等于归还已固定 RAM 给操作系统；主机压力持续时需停止/重启为更小的池。

ZDR 禁止启用跨请求 CPU KV；不会擅自把 ZDR 改为 kv。GPU 周期 reset 不清 connector、不换盐；整代到期或压力清理使用 reset_external=true，成功后轮换盐，避免过期缓存继续复用。监控和日志不持久化用户提示或 KV。

0.3.9 修复缓存管理接口接入：固定上游将 reset 接口放在开发模式下，0.3.8 未注册这些接口。现在由仅监听本地后端的私有鉴权 middleware 复用上游三个缓存处理函数，保持 `VLLM_SERVER_DEV_MODE=0`，不开放开发 RPC。上游函数的 CPU 集成验证见最新审查报告；此前 0.3.8 的 mock 测试未覆盖注册问题。

## 经用户同意调整的交付方案：全局分层周期

为避免在通用网关越过 scheduler 直接释放在途块，采用有界池和全局缓存代次，不做逐会话精确迁移：

1. CPU 副本由原生 connector 即时存储，不等 10 分钟才第一次复制，命中由上游回载。
2. 每 600 秒到 GPU 周期边界，停止新请求进入过期代，等在途请求完成后只 reset GPU prefix，保留 CPU 池和同一会话的隔离盐，使后续请求仍能命中 CPU 副本。
3. 整代缓存每 1800 秒到期，排空后 reset GPU＋external connector，成功后轮换隔离盐。GPU 清理不延长此期限。因此这是整代最多约 30 分钟的逻辑保留（在途可推迟），不是每条记录严格 GPU 10 分钟后再给 RAM 30 分钟。
4. GPU/RAM 压力或监测失败优先于周期：立即停止新准入，排空后清理两层。不得释放正在读写的 KV。资源压力持续仍返回 429，不以清掉逻辑缓存伪称已归还预分配 RAM。
5. reset HTTP 失败、success=false 或畸形正文都不能推进周期或盐；后续请求只能重试清理，不能绕开。并发在锁下管理，避免请求和回收竞态。

可用 `gpu_kv_cycle_seconds` / `host_kv_cycle_seconds` 调整，均为正整数不超过一小时，CPU 周期不得短于 GPU。原 `cache_ttl_seconds` 继续用于不启用 CPU 卸载时的老单层路径。CPU 池启用后这些新周期控制其代次；相同 `X-Budian-Session` 才允许同用户前缀复用，不带会话标识则隔离。

此改动实现了可在现有 vLLM 接口安全表达的逻辑回收，不声称硬件物理擦除、完整 decode 会话快照或在线可伸缩池。真实混合 attention/SSM、视觉与 MTP 的状态覆盖仍需实际权重/GPU 验收。服务时长、碎片和外部负载无法仅靠 CPU 测试保证；容量不足明确失败/限流，不承诺任意负载都能稳定运行。

30 份 128K 不是承诺容量。缓存按全模型 KV/状态与量化实际字节计算，不按 A3B 激活参数估算；完整历史也可能只有部分前缀块命中。90/100GB RAM 和 32GB VRAM 未必足够。

## 四轮验收矩阵（均未执行）

> 历史记录（27B/FP4 时期）：下表保留原样；Qwen4 的验收矩阵尚未制定（需先解决 5090/4080 的权重可行性），不得把本表当作 Qwen4 验收依据。

本表 FP4 指既定标准／MXFP4 路径。NVFP4 仅作 [预留加载兼容](nvfp4-compatibility.md)，按用户要求不纳入本表，也不追加测试轮次。

| 权重 | KV | 必测 |
|---|---|---|
| FP8 | BF16 | 视觉、大海捞针、烟测/基准、原生与自适应 MTP |
| FP8 | FP8 | 同上，并核查 KV scale/质量 |
| FP4 | BF16 | 同上，并对照 FP8 权重误差 |
| FP4 | FP8 | 同上，并分离权重与 KV 的损失 |

保留原生固定 MTP 和默认自适应验证的关闭/开启对照。出现问题应先保留不含用户内容的环境、版本、错误类型与性能记录，再用固定 MTP或关闭 CPU offload 的同权重 vLLM 对照；不能自动回退到明文请求日志，或把新格式权重交给不支持的旧 vLLM。

## DeepSeek 源码调研

已查看 [DeepInfer README](https://github.com/deepseek-ai/DeepInfer/blob/main/README.md)和[置信度 MTP 变长调度](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py)。其公开实现针对 DeepSeek 的特定模型/运行时，不能直接套到 Qwen 的注意力与 KV 布局。本项目继续复用已接入、经过 CPU 数学/配置审计的 vLLM AV；没有复制未经适配的 DeepSeek kernel，也没有新增其性能收益声明。[FlashMLA](https://github.com/deepseek-ai/FlashMLA)的新 KV 格式同样不能与我们的普通 FP8 KV 混同。

## 本轮代码审计

133 项 CPU 测试通过、零跳过；包含预算边界、ZDR 冲突、GPU reserve 计算、真实传递的 connector argv、运行期压力及外部缓存 reset 请求检查。原有 MTP 动态验证与其 3 组上游 CPU 数学检查继续通过。Ruff/字节码/源码契约通过，Bandit 无 HIGH，保留 12 LOW/3 MEDIUM 原始记录。

新增 subprocess 告警为固定 argv 的 nvidia-smi 调用（无 shell）；/dev/shm 告警对应只读容量检查，不是在公共目录创建不安全临时文件。其他既有告警处置见 audit.md。证据在 docs/audit-0.3.8/。测试使用 CPU、合成显卡容量和 mock transport，**没有执行真实 GPU→RAM→GPU KV 搬运**。

本轮按用户同意的简化方案完成编码交付。测试还覆盖 GPU-only reset 保留 CPU 命名空间、两层 reset 轮换盐、清理失败重试、不在活跃请求期间 reset、非有限显存数据失败关闭准入。没有 GPU，不宣称 GPU 搬运、热命中收益或运行稳定性已实测。

## 事实来源与待办

- 数字来源：[Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)、[vLLM 升级差异](vllm-upgrade-diff.md)。
- `pending_verification`：MambaSpec 状态在 offload connector 下的真实搬运/回载；`commit_hits`/`on_step_end` 接入后的会话记账；20.5/41 GB n-gram 表在 4090/5090/AutoDL 实例上的实际 host 压力；sm120 fp8 KV 的回载行为。

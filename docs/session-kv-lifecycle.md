# 逐会话 KV 生命周期：设计与实施边界（2026-11-21）

> 2026-12-10 更新：CPU 状态机现在从 GPU 阶段实际结束时起算完整的 1800 秒 host 窗口；无压力、准时回收时为 T0+600 秒进入 host 阶段、T0+2400 秒到期。`enforce` 缺少真实 GPU/CPU 回收器时会拒绝启动。真实逐会话块归属、设备迁移和 GPU 实测仍未完成，默认全局代次策略并不提供这一合同。新锁定 vLLM `e6cb0014` 含 SM12x QSA NVFP4 KV 路径，取代下文历史版本对 SM12x 的否定判断。

> 2026-12-11 更新：新增未接线的 CPU 逐键失效原语 `budian/session_kv_cpu.py`。它只接受固定哈希的原生 manager/LRU、调用方提供的独占归属判断，以及空闲、已就绪、无租约的块；调用方必须已持有原生锁。测试执行了从固定源码提取的 `_invalidate` 函数，但其 policy、chunk 和锁环境均为测试替身。这不代表真实 manager 集成、GPU 回收或空闲 sweep 已完成。

> 新增 `budian/session_kv_gpu.py`：对 GPU 块校验完整别名快照、引用、未物化状态和调用方提供的独占归属/CPU 副本/传输保护判断，再调用固定哈希的 `BlockPool.evict_blocks`。显式 observe 模式使用外部 connector 在请求结束时采集 GPU 块快照，但只作观察；共享块完整归属、回收器绑定和空闲 sweep 仍未实现。CPU 测试使用上游方法主体和合成块，不能证明实际调度与传输时序。

> observe 模式还在请求释放块前、native manager 锁内尝试观察 GPU 块到 CPU chunk 的映射。该观察按 group 和 `blocks_per_chunk` 校验完整块、前缀哈希、实时块表及 CPU ready 状态；不会用单个 GPU 块哈希映射多块 chunk，只有整个 chunk 的全部块哈希都匹配且 chunk ready、无共享引用、未失效时才报告。固定 scheduler 暴露的 load/store 作业按请求 ID、offload key、fenced/deferred block 和块级待处理作业索引归因：其他请求的在飞作业只排除其实际触及的 key/块，不再一律抑制全部结果；reset fence 或无法归因的作业仍整体抑制并返回显式、无内容的 `incomplete_reasons`。请求结束后才完成的传输走有界只读 late-observation：结束时把已通过 GPU 全块哈希校验、但当时因可归因待处理工作未确认的 chunk 暂存，后续 step 边界在 native lock 内只复查 CPU ready、未失效和 `ref_cnt == 0`；GPU 块表可能已释放，因此 late 结果不重新断言块关联。所有结果只累加进程内计数，不保留请求内容，也不能授权回收。固定 Qwen4 QSA 后端对 connector 的兼容性与 GPU 数据一致性仍未验证。

> 2026-12-12 软件复核：**观察与记账的软件部分已实现**——所有权分配/抢占事件补丁、GPU 池复用/别名/reset 事件补丁、空闲唤醒补丁、`budian/session_kv_copy_observation.py` 的块→chunk 只读观察，以及 `SessionAwareManager` 对新 `commit_hits`/`on_step_end` 协议的适配；对应 CPU 合同测试见 `tests/test_session_kv_ownership_patch.py`、`test_session_kv_pool_patch.py`、`test_session_kv_idle_integration.py`、`test_session_kv_copy_observation.py`、`test_session_kv_manager.py::StepProtocolTests`。这些补丁均默认不应用，事件覆盖故意保持 incomplete。**仍待 GPU/多进程验证**：真实 QSA connector 兼容性、D2H/H2D 数值与时刻、共享前缀/复用/抢占时序、Mamba 状态、多 engine 定时器，以及 `enforce` 所需的 GPU/CPU 回收器绑定。`enforce` 继续拒绝启动，不能把观察计数当成回收安全。

> **当前目标模型：Qwen4-35B-A3B（2026-12-05）**。事实：`model_type=qwen4_moe`（text 侧 `qwen4_moe_text`），40 层 hybrid —— **30×Gated DeltaNet 线性注意力 + 10×Qwen Sparse Attention（QSA）**；256 experts / top-8 + 1 shared；原生 **1,048,576** 上下文；**1 层 MTP**（官方推荐 3 drafts + `index_share_for_mtp_iteration=true`）。权重：BF16 105.84 GiB（GPU 72.7 GB + host n-gram 41 GB）/ 官方 FP8 60.2 GB（GPU 39.7 GB + host 20.5 GB）。来源见 [Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)。**旧模型数字只作历史，未实测项一律 `pending_verification`。**

> 状态（2026-12-12）：**软件观察/记账层与接入骨架已实现，逐会话强制执行和 GPU/多进程验收未完成**。策略层、执行层、新 offload 协议适配、ownership/pool 事件观察、空闲唤醒与 copy observation 有 CPU 合同测试；真实 GPU→RAM→GPU 搬运、Mamba 状态覆盖和 `enforce` 回收器均未验收。本文 §4 的 `ecd1e125` 接口映射保留为历史记录。
>
> 前置阅读：`docs/zdr-memory-kv.md`、`docs/blackwell-host-kv.md`、固定上游 `ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77`。


## 0. Qwen4 目标与上游协议更新（2026-12-05）

本文其余部分（2026-11-21 设计稿、固定 commit `ecd1e125` 的接口映射）保留为**历史记录**；在 Qwen4 目标与升级后的 vLLM 快照 `1c6a23c` 下，生命周期合同有三处必须扩展：

1. **offload/回收对象必须覆盖 MambaSpec 状态**：Qwen4 的 30 个 GDN 层与 1 个 PLE `short_conv` 层返回两个 `MambaSpec`（`vllm/models/qwen4_exp/nvidia/model.py:1006-1030`；`vllm/v1/kv_cache_interface.py:549-575`）。每并发序列 ≈**61.5 MiB（无 MTP）/≈63.0 MiB（MTP=3）**，ssm 为 float32、conv 为 bf16、PLE short_conv 为 bf16 且 `tp_replicated=True`。注意：`BlockPool.evict_blocks` 只作用于 attention 块；**会话回收必须显式覆盖 Mamba 状态的 checkpoint/生命周期**，不能把「GPU KV 块已释放」当作「会话状态已回收」。本文 §4 的 `prepare_load → complete_load` 保护窗同样适用于回载 Mamba 状态。
2. **新快照的 offload 协议变化（`ecd1e125` → `1c6a23c`）**，会直接影响本文 §4/§6.1/§6.2 的接线：
   - `OffloadingManager.prepare_store(keys, req_context, trigger=…)` 新增 `trigger` 关键字（`vllm/v1/kv_offload/cpu/manager.py:305`）；
   - 调度器不再直接调用 `manager.complete_load/complete_store`，改为 `commit_hits(...)`（`offloading/scheduler.py:1068,1255`）+ `manager.on_step_end(StepEndContext)`（`scheduler.py:1787,1796`）；native 在 `on_step_end` 内收尾（`cpu/manager.py:613-624`）。
   - 因此当时 `budian/session_kv_manager.py` 的纯委托包装与 `complete_load/complete_store` 覆写在升级后会**静默失准**（`complete_store` 新签名要求 `trigger=`/`success=`，且 wrapper 覆写会被 native 的 `self.complete_*` 绕过）。这是当时的 P0 改造项；2026-12-12 已适配 `commit_hits`/`on_step_end` 与关键字参数，见 §6.1 与 [vLLM 升级差异](vllm-upgrade-diff.md) §5.1。
3. **host RAM 要求**：Qwen4 的 20B n-gram/PLE 表默认 host 常驻：FP8 变体 **20.5 GB**、BF16 变体 **41 GB**，再加每引擎运行时余量；4080/4090/5090/RTX PRO 6000 的 host RAM 都不能低于此值 + 数 GiB。CPU KV 池预算（本文 §1 的 `cpu_kv_cache_gib`）必须与 n-gram 表共享同一 host RAM 上限，不能分别按「最多一半 RAM」各自预算。
4. **Qwen4 的 MTP/AV 默认**：MTP 固定 3 drafts + `index_share_for_mtp_iteration=true`；native adaptive verification 模型级关闭（reason `qsa_pending_verification`）。若未来把 AV 打开，`query_start_loc` 的设备端变长语义会进入 `on_step_end`/step 记账路径，需要重新验证（`pending_verification`）。
5. **硬件分层**：sm120（5090 / RTX PRO 6000 Blackwell）不能用 Qwen4 NVFP4 KV（`qsa.py:443-451`，major=12 被拒），回载的 GPU 端 KV 只能是 bf16/fp8；SM100 才自动 nvfp4。5090/4080 官方 FP8 装不下，必须 4-bit 或换卡（见 [四卡硬件矩阵](qwen4-hardware-matrix.md)）。

## 1. 当前实现与缺口

现有代码（`budian/gateway.py`、`budian/host_kv.py`）提供：

| 机制 | 现状 |
|---|---|
| 会话命名空间 | `cache_salt = HMAC(启动私钥, X-Budian-Session)`；无头请求用随机值隔离 |
| GPU 回收 | 全局代次 `CacheCycles`，默认 600 秒，到点 `reset_prefix_cache` |
| CPU 池 | 原生 `CPUOffloadingSpec`（shm，LRU），默认关闭 |
| 整代回收 | 1800 秒或压力触发 `reset_prefix_cache?reset_external=true`，成功后轮换盐 |
| 安全边界 | 有在途请求时不 reset；reset 失败不推进代次 |

**缺口**：以上都是**全局整代**语义。无法表达：

- 某会话 GPU 空闲 600 秒后，只失效**该会话**的 GPU prefix hash，而 CPU 副本继续可命中；
- 该会话 CPU 副本再空闲 1800 秒后，只释放**该会话**的 chunk；
- 一次命中只重置**该会话**的计时，而不是所有人；
- 回收必须避开活跃引用、`prepare_load` 保护窗与写 pending。

把全局 `CacheCycles` 改名不算完成。

## 2. 目标语义（本次要实现的部分）

对每个会话键 `S`（服务端不透明值，不落盘）：

```
T0  请求命中/写入 S 的 prefix → GPU 阶段计时重置
T0+600s（GPU 空闲）→ 计划移除 S 的 GPU prefix hash；CPU 副本保留
   └ 命中 CPU 副本并回载 GPU → 回到 GPU 阶段，计时重置
T0+2400s（GPU 阶段结束后 CPU 空闲 1800s）→ 计划释放 S 的 CPU chunk
压力事件 → 在安全点优先回收最旧的安全会话（可早于 TTL）
```

计时基准是**实际命中/完成**，不是收到 HTTP 请求的时间。

不正确但容易被误认成完成的实现：记录网关请求时间、只轮换 salt、只删除 policy 字典、只 `del` 哈希表条目。

## 3. 术语与不变量

- **会话键**：`session_digest = HMAC(启动私钥, 原始头)`。原始会话字符串不写盘、不进日志、不进指标标签。
- **块归属声明（claim）**：`(block_id, generation, key_hash_alias)`。一个物理块可能对应多个 partial/full hash，必须按别名分组处理。
- **代次（generation）**：每次连接器/盐重建递增；跨代次的 claim 一律视为失效，不做回收动作。
- **活跃引用**：调度器 `ref_cnt > 0`、`prepare_load` 到 `complete_load` 之间的 pin、写 pending 三者任一成立即活跃。

不变量：

1. **不删活跃块**：计划阶段只产出候选，执行阶段必须在同一锁域内复核活跃性。
2. **不跨代次回收**：`claim.generation != current_generation` 时丢弃 claim，不调用上游。
3. **不重复释放**：释放是幂等的；同一块第二次释放只能是 no-op。
4. **失败不推进**：任何上游错误都必须保持"仍到期"，并让准入继续按现有逻辑阻塞或降级。
5. **不猜测布局**：只处理 connector 实际报告过的块；不对 attention/SWA/Mamba/MTP 的布局做假设。
6. **ZDR**：会话原值、token、文本与图片特征不保存；offload key 和 observe 模式的 GPU 前缀哈希别名暂存在进程内存，可能关联内容，不能写入日志、指标或持久化。GPU 快照全局最多 32768 个块，每块最多 8 个别名，超限块不采集；reset 时失效，进程结束后消失。

## 4. 上游接口映射（固定 commit）

> 历史记录：本节按 `ecd1e125` 编写；升级到 `1c6a23c` 后 `prepare_store` 增加 `trigger=`、收尾改走 `commit_hits`/`on_step_end`，见 §0.2 与 [vLLM 升级差异](vllm-upgrade-diff.md)。

| 用途 | 上游符号 | 约束 |
|---|---|---|
| 取得真实块池 | `KVConnectorBase_V1.bind_kv_cache_manager` → `bind_gpu_block_pool` | 从 scheduler 侧接入，网关不直接碰 allocator |
| 移除 prefix hash | `BlockPool.evict_blocks(set[int])` | 只在确认无活跃引用后调用；本身不减少 `ref_cnt` |
| 读 hash 别名 | `block_pool.cached_block_hashes_by_block` | 一个块可有多个 hash，必须成组失效 |
| 原生引用与空闲队列 | `BlockPool.touch` / `free_blocks` | 不重复递减；不把 TTL 到期当作"归还 VRAM" |
| 每请求上下文 | `ReqContext.req_id` / `kv_transfer_params` / `set_state` | `req_id` 是请求 ID，**不是**会话；会话映射由网关注入 |
| 加载保护窗 | `OffloadingManager.prepare_load` → `complete_load` | 期间块必须视为活跃 |
| 写 pending | `prepare_store` / `complete_store` | pending 状态不可回收 |
| 调度串行安全点 | `_build_connector_meta` → `on_schedule_end` | sweep 必须落在 scheduler 序列内，不能任意后台线程逐块删 |
| 请求结束 | `request_finished_all_groups` | 以 engine 结束为准，不以 HTTP 断开为准 |
| CPU 策略 | `cpu/manager.CPUOffloadingManager`、`cpu/policies/lru.LRUCachePolicy` | chunk 计数、evictable、free-list、generation、event 必须同步维护 |
| 引擎侧定时入口 | `EngineCoreProc._handle_client_request` UTILITY、`core_client.call_utility_async` | 只允许固定的私有方法名；不开启 `VLLM_SERVER_DEV_MODE`，不暴露任意 RPC |

## 5. 状态机

```
           命中/写入
  ┌────────────────────────────┐
  ▼                            │
ACTIVE ──请求结束──► GPU_IDLE ──600s──► CPU_ONLY ──1800s──► EXPIRED
  │                    │                  │
  │ 压力               │ 压力             │ 压力
  └────────► EVICTING ◄┴──────────────────┘
                │ 成功
                ▼
             EXPIRED（或回落到 CPU_ONLY，取决于回收层级）
```

规则：

- `ACTIVE` 不计 TTL；`active_refs > 0` 时任何层级都不得回收。
- `GPU_IDLE` 只出 GPU 层回收计划。
- `CPU_ONLY` 出 CPU 层回收计划。
- `EVICTING` 是串行化的中间态，同一会话同时只有一个回收任务。
- 回载成功（CPU→GPU）后回到 `ACTIVE` 并重置 GPU 计时。
- 任何一步失败 → 回到原状态，记录 `failed_*` 计数，不改变计时起点。

## 6. 数据结构（拟新增 `budian/session_kv.py`）

```python
@dataclass
class BlockClaim:
    block_id: int
    generation: int
    aliases: tuple[str, ...]   # 上游 hash 别名，内部使用，不落盘

@dataclass
class SessionRecord:
    digest: str                # HMAC，不可逆
    generation: int
    claims: dict[int, BlockClaim]   # GPU 块
    offload_keys: dict            # 有序 set（dict 当 set 用）；计划时物化 tuple
    active_refs: int
    pins: int                  # prepare_load 保护窗
    phase: Literal['gpu', 'cpu', 'expired']
    last_hit: float            # monotonic
    gpu_deadline: float
    cpu_deadline: float
    fail_count: int
```

GPU 块 ID 与 CPU offload key 必须分开保存：GPU 回收后块 ID 失效，但 CPU chunk 仍在，CPU 阶段要按自己的 key 释放。`EvictionPlan` 因此同时携带 `block_ids` 与 `keys`，执行层只使用对应层级的那一组。

注册表接口（纯逻辑，可注入时钟，CPU 可测）：

```python
class SessionKVRegistry:
    def begin(self, digest, now) -> SessionRecord
    def hit(self, digest, claims, now, keys=()) -> None      # 全量替换（请求完成）
    def touch(self, digest, claims, now, keys=()) -> None    # 增量合并（按 key 的 lookup/load）
    def finish(self, digest, now) -> None
    def expire(self, now, pressure=False) -> list[EvictionPlan]
    def complete(self, plan, success, now) -> None
    def rotate(self, generation) -> None
```

约束：

- 注册表本身**不执行**任何上游操作；`EvictionPlan` 交给调度安全点执行。
- 有界：最多 N 个会话（默认与 `max_num_seqs` 同阶），超限按最旧回收。
- 不持有明文会话键。

## 6.1 已实现的执行层（P0.2）

`budian/session_kv_runtime.py` 提供两个可注入依赖的类，不 import vLLM：

- `SessionRequestTracker`：`req_id → HMAC 会话摘要` 映射；无会话/空会话请求直接隔离；会话原值不保存；重复活跃 req_id 拒绝；`pin/unpin` 表达 `prepare_load` 保护窗。
- `SessionEvictionExecutor`：从注册表取计划，在调用前**再次复核**活跃块；持可选锁执行；失败调用 `complete(plan, False)` 并保留到期状态；`max_batch` 限制单次批量。

执行器的真实调用点应由 connector 适配器放在 `on_schedule_end`（scheduler 序列内）。本阶段只交付并测试执行层本身，**没有**接入上游 connector。

`budian/session_kv_manager.py` 提供 `SessionAwareManager`：包装原生 `OffloadingManager`，把 `on_new_request/lookup/touch/prepare_load/complete_load/complete_store/on_request_finished/on_schedule_end` 映射到 tracker/executor。2026-12-12 起它同时适配新版 `commit_hits`/`on_step_end(StepEndContext)` 收尾协议，并按 native 签名转发 `prepare_store(trigger=)` 与 `complete_store(trigger=, success=)`；旧 manager 保留旧回调回退。其余 manager 接口（`reset_cache`、`get_stats`、`config_info`、`take_events`、`shutdown`、`has_pending_work` 以及 `lock`）通过 `__getattr__` 与属性原样转发，避免包装后缺少 scheduler 需要的调用面。会话值从 `req_context.kv_transfer_params['_oryn_session']` 读取后立即哈希，原值不保存。

**客户端无法伪造会话命名空间**：网关 `normalize` 的 `ENGINE_FIELDS`（含 `kv_transfer_params`）会直接拒绝自带这些字段的请求（400），`extra_body` 同样被拒绝；服务端注入必须走内部路径，且只注入自己的摘要。

**热路径**：lookup 按 key 到达，每次只做 O(1) 的 `note_activity`，key 先进入每请求缓冲（`key_buffer_limit` 默认 32768，达到即提前 flush），在 `complete_load/complete_store/on_request_finished/on_schedule_end` 一次性合并。`offload_keys` 内部用有序 dict 当 set 用，只在出计划时物化 tuple；`expire` 在无到期、无溢出时走 O(1) 快速路径。基准：8192 个 key 约 25 ms；16k key 拆成 1000 批 flush 从修复前约 1000 ms 降到 7.7 ms。

**开关与回退**：`SessionAwareManager(mode=...)`：

- `off`：纯委托，不建立任何会话记录（回退到原生行为）；
- `observe`：正常记录归属与到期计划，但只累计 `observed_plans`，不执行任何销毁调用，也不做 phase 迁移或 prune（`expire(plan_only=True)`）；
- `enforce`：默认值，完整执行回收。

未接线时默认不会被构造；接入 spec 时应显式传入模式。

**有界与泄漏保护**：`request_max_age_seconds`（默认 `None`，关闭）会在 `on_schedule_end` 释放超过该时长的活跃请求：先 flush 其缓冲 key，再 `finish`，计数进入 `stale_requests`。`blocked` 记录不计入注册表上限判断，避免长期阻塞拖慢快速路径；非重试失败时会重算最小 deadline。

**指标语义**：`stats()['blocked_records']` 是当前阻塞记录数，`blocked_total` 是累计进入阻塞的次数；`rotate` 只清前者。`forget()` 会同步递减阻塞/过期计数并重算 deadline。

该包装层没有 import vLLM，也没有注册为 out-of-tree spec；真实接线仍需 vLLM 环境。

失败语义：

- 可重试失败：`complete(plan, False)` 保持到期，`fail_count` 递增，下轮继续尝试。
- 不可重试失败（默认 `MemoryError`，可配置）：`complete(..., retryable=False)` 把记录标为 `blocked`，`expire` 不再产出计划，计数进入 `blocked_records`。恢复需要 `rotate(generation)` 走整代重建，而不是无限重试。
- `SessionRequestTracker.start` 对同一 req_id + 同一会话幂等（引擎重试不会打断 connector）；同一 req_id 绑定不同会话是编程错误，直接报错。
- connector 必须在所有终止路径调用 `finish`（`finally`），否则 `active_refs` 泄漏、该会话永不回收。

## 6.2 接入方式（已编码，未在真实 engine 验证）

- 配置 `session_kv_mode = off | observe | enforce`，默认 `off`；非 `off` 要求启用 CPU 池与 KV retention。
- `host_kv.plan` 在非 `off` 时把 spec 切到 `SessionKVOffloadingSpec`（`budian.session_kv_spec`），并把模式、GPU/CPU 周期写入 `kv_connector_extra_config`。
- observe 模式下 spec 构建失败或参数非法时记录异常并返回原生 `CPUOffloadingManager`，服务继续以普通 CPU offload 运行。
- 网关在 `normalize` 之后注入 `kv_transfer_params['_oryn_session'] = 会话原值`（`normalize` 已拒绝客户端提交的 ENGINE_FIELDS）。
- `observe` 会选择 `SessionKVObservingConnector`，只读采集副本与空闲观察；`off` 保持原生 spec。
- `enforce` 需要绑定 GPU block evictor 与 CPU 逐 key 回收；当前未提供，preflight 直接报错，spec factory 也会拒绝构建，不会静默回退成“看似 enforce”。

## 7. Sweep 执行顺序（实现时）

1. 准入/调度安全点取得锁。
2. 复核 `generation` 与活跃引用。
3. GPU 层：`evict_blocks(candidate_ids)`。
4. CPU 层：通过 `CPUOffloadingManager` 的协调方法移除，维护 policy/free-list/计数。
5. 失败：不推进 deadline，`fail_count += 1`，连续失败升级为阻塞准入。
6. 成功：更新 phase 与计数，释放锁。

禁止：在任意后台线程直接逐块删除、直接改 CUDA allocator、以全局 reset 冒充逐会话回收。

## 8. 多引擎与多 DP

- 会话状态可能分布在多个 engine core；sweep 必须覆盖拥有该会话状态的全部引擎。
- 只扫默认 core 不能宣称全服务到期。
- DP 场景下 `kv_transfer_params` 需要携带引擎可识别的会话摘要；客户端同名字段必须被覆盖或校验。

## 9. 可观测性

新增计数器（无内容、无会话标识）：

```
oryn_session_kv_records
oryn_session_kv_gpu_evictions_total
oryn_session_kv_cpu_evictions_total
oryn_session_kv_failed_evictions_total
oryn_session_kv_active_refs
oryn_session_kv_sweep_seconds
```

指标标签只允许层级与结果，不允许会话值。

## 10. 测试计划

CPU、确定性时钟、无 GPU（必须标注为 CPU 证据）：

1. 600s 边界：599 不回收，600 只出 GPU 计划。
2. host 阶段满 1800s 后才生成 CPU 计划；准时回收时为 T0+2400s。
3. 命中重置：一次成功命中后，两个 deadline 都重新开始。
4. 活跃保护：`active_refs > 0` 与 `prepare_load` 保护窗内不出计划。
5. 代次失效：旧 generation 的 claim 不产生任何上游调用。
6. 幂等：重复 `complete` 不重复计数。
7. 失败保持：上游失败后仍到期，失败计数递增，准入不放开。
8. 并发同会话：两个请求同时命中，计时与引用计数正确。
9. 块复用：block_id 被重新分配后，旧 claim 不误删新块。
10. 压力：压力事件可早于 TTL，顺序为最旧安全会话优先。
11. 注册表上限：超过 N 个会话时有界回收。
12. ZDR：会话原值不进入注册表；进程内保存的 offload key / 前缀哈希不出现在日志、指标或持久化。
13. 与原生 manager 的 CPU 方法联测：用真实 `CPUOffloadingManager`/`BlockPool` 的 CPU 路径，mock 必须显式标记。
14. 配置关闭：`cpu_kv_cache_gib=0` 或 `--no-kv-retention` 时行为与当前基线一致。
15. 随机序列不变量：begin/finish/hit/touch/pin/unpin/expire/complete/rotate 的 20 组种子、每组 400 步，断言不产生活跃/阻塞/过期计划、计划与归属一致、代次一致；同种子可重放。
16. 热路径回归：8192 个 key 的逐 key lookup + 一次 flush 必须在 5 秒内完成（修复前约 40 秒），并断言整步只触发一次合并。
17. 网关边界：客户端直接或经 `extra_body` 提交 `kv_transfer_params` 必须返回 400，且不产生上游请求。
18. 假引擎端到端：按真实回调顺序 `on_new_request → lookup → prepare_load → complete_load → on_schedule_end → on_request_finished` 驱动，覆盖 600/1800 边界、活跃阻止、命中重置、并发同会话、瞬时重试、永久阻塞与 rotate 恢复。
19. 模式开关：`off` 零簿记、`observe` 只计数不执行、`enforce` 完整执行；非法模式拒绝。
20. 超龄请求：配置 `request_max_age_seconds` 后，超时请求先 flush 再 finish；默认关闭；非法年龄拒绝。
21. 有界性：blocked 记录不计入上限判断，且永久失败后最小 deadline 重算。
22. 多批 flush：16k key 拆成 1000 批（每批 16）必须在 2 秒内完成；key 缓冲达到 `key_buffer_limit` 时提前 flush，非法上限拒绝。
23. claim 轻量化：`BlockClaim` 不再保存别名（上游 `evict_blocks` 已删除全部别名），frozen+slots 降低单条内存。
24. 指标与清理：`blocked_records` 为实时值、`blocked_total` 为累计值；`forget()` 同步计数并重算 deadline；observe 使用 `plan_only` 不迁移 phase / 不 prune；isolated lookup 不缓冲 key；缺失 native 时抛 `AttributeError`。
25. 接入 wiring：`session_kv_mode=observe` 时 `host_kv.plan` 选择 `SessionKVOffloadingSpec` 并写入模式与周期；默认 `off` 保持原生 spec；非法模式、缺 CPU 池或缺 retention 均拒绝。
26. 工厂：observe 无需 evictor；enforce 缺任一 evictor 拒绝；周期/缓冲/超龄参数透传；非法参数拒绝。
27. 网关注入：启用时转发体携带 `kv_transfer_params['_oryn_session']`，无会话头时注入 64 位随机值；关闭时不注入；客户端自带 ENGINE_FIELDS 仍返回 400。

需要在 GPU 上另行验收（本次不做）：

- D2H→H2D 数值等价；
- 混合状态（SWA/MTP/量化）覆盖；
- **Qwen4 的 MambaSpec 状态（GDN 30 层 + PLE short_conv）在逐会话回收/回载中的完整覆盖**；
- 显存余量、热命中收益、长时稳定性；
- 真实 systemd 重启恢复。

## 11. 分阶段实施

| 阶段 | 内容 | 完成证据 | 当前状态 |
|---|---|---|---|
| P0.1 | 策略层 `budian/session_kv.py` + 单元测试 | CPU 测试全绿、无跳过 | **完成**：21 项 |
| P0.2 | 执行层 `budian/session_kv_runtime.py`：请求映射、活跃复核、失败保持、批量上限 | CPU 测试全绿 | **完成**：17 项 |
| P0.3 | connector 适配器 + 引擎安全点接入（`on_schedule_end` / `on_step_end` / 私有 utility） | 真实上游 CPU 方法联测 + 合成 engine 审计 | **软件已完成**：spec/配置/网关注入、step 协议、ownership/pool 事件、空闲唤醒、copy observation 均有 CPU 合同测试；**仍缺**生产回收器绑定、权威全事件覆盖和真实 connector/多进程验证 |
| P0.4 | GPU 验收 | 真机 D2H/H2D 与热命中数据 | **blocked**：无 GPU/权重；`enforce` 保持拒绝启动 |

## 12. 明确不做的事

- 不恢复 OpenJEV；
- 不改 RoPE、不宣称 264K 质量通过；
- 不新增 FP4 KV；
- 不用全局 reset 改名冒充逐会话；
- 不在没有 GPU 证据时声称物理迁移已验收；
- 不把客户端 `req_id` 当会话。

## 13. 待决问题（需要证据，不能猜）

以下结论来自固定 commit `ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77` 的源码阅读，不是运行结果。

1. **已答：多别名块的安全失效。** `block_pool.py:182` 的 `cached_block_hashes_by_block` 是 `dict[int, set[BlockHashWithGroupId]]`；`evict_blocks`（811 行）经 `_maybe_evict_cached_block` → `_remove_cached_block_hashes` 删除该块的全部别名，`ref_cnt > 0` 时只去哈希、不释放块。因此按块 ID 调用是安全的，不需要在执行层自行分组别名。
2. **已答：CPU 层没有公开的单 key 移除接口。** `CPUOffloadingManager` 只暴露整池 `reset_cache()`（`cpu/manager.py:446`）；`LRUCachePolicy.evict(n, protected)`（`cpu/policies/lru.py:115`）按 LRU 在“非保护”集合里选 n 个，不能指定目标 key。真正的逐 key 移除需要子类在 `manager.lock` 内校验 `chunk.ref_cnt == 0`，然后调用 `policy.remove(key)`、`_free_chunk(chunk)`、递减 `_num_evictable_cache_chunks`、同步 `counts` 并发出事件。这会耦合私有成员，必须绑定精确文件哈希并在不匹配时拒绝启用。这是 P0.3 的具体工作项。

   同一轮确认：`OffloadKey = NewType("OffloadKey", bytes)`（`vllm/v1/kv_offload/base.py:27`），CPU key 是 **bytes**，不是字符串。策略层已按 bytes/str/int 校验。
3. **未答：多 engine 场景下会话状态的归属查询接口。** 需要真实 DP 引擎观察，当前无法从源码单独确定。
4. **部分已答：partial tail/分组。** 固定上游的 offloading scheduler 已负责 `_build_partial_tail_store_jobs`、`_build_aligned_boundary_store_jobs` 与分组作业；适配器应直接消费其作业 key，不应重新推导布局。仍需真实 SWA/MTP 引擎测试确认覆盖。

## 14. 事实来源与待办（2026-12-05）

- 数字/协议来源：[Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)、[vLLM 升级差异](vllm-upgrade-diff.md)。
- `pending_verification`：Qwen4 MambaSpec 状态的 D2H/H2D 与逐会话回收；`commit_hits`/`on_step_end` 接线后的记账与命中语义；AV 若开启对 step 记账的影响；sm120 fp8 KV 回载。

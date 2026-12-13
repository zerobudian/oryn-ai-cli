# vLLM 升级差异报告：`ecd1e125` → `1c6a23c`（对 Oryn 集成面）

状态：取证完成（2026-12-05）。只读分析，未修改任何代码，未在 GPU 上运行任何 vLLM。

> **2026-12-12 复核（只读，无 GPU）**：§0–§7 保留 2026-12-05 的 `1c6a23c` 取证基线，作为历史记录；
> 本文不回写当时的结论。当前锁定已推进到 `e6cb0014d5d6295c3cd09dc73208b024e8937d7e`
> （`docs/upstream-lock.json`、`upstream/SOURCES.json`，archive sha256 `c4f2c204…`；`1c6a23c` 保留为
> `previous_commit`）。本轮在 `e6cb0014` 归档上重跑 `tools/audit.py:source_contract`，结果为
> **24/24 PASS**；`mtp-sm120`、`av-cpu-costs`、两个 AWQ 补丁以及
> `session-kv-{idle-wakeup,ownership-events,pool-events}` 共 7 个清单均上下文唯一命中、重放哈希一致。
> §5 的 8 条 Oryn 侧待办已逐条对照当前代码与 CPU 测试，状态见 **§5.1**：均已落地，但证据仅限源码/CPU，
> **没有** GPU、真实 engine、权重加载、传输时序或模型前向验收；§6 的 `pending_verification` 仍有效。

本报告的依据全部可复现：旧树 `/root/workspace/vllm-diff/old`（`ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77`，8,410 文件）、
新树 `/root/workspace/vllm-diff/new`（`1c6a23c270ec8278efe23a0bdec04487c4718e5a`，10,127 文件，tar sha256
`46b8237fa0babb6ddf73cd8ae6f67ee1196b942cf900a3379fc64bc2672641e3`）。判定手段是 AST 符号解析、逐字面量契约匹配、
补丁上下文计数 + 内存中重放后的 SHA256 比对，**没有** import vLLM、没有 CUDA、没有模型前向。

---

## 0. 既成事实（本轮起点，不再建议/重复执行）

1. **锁定已升级完成**：`docs/upstream-lock.json` 与 `upstream/SOURCES.json` 已指向
   `1c6a23c270ec8278efe23a0bdec04487c4718e5a`，archive sha256 为 `46b8237f…`，并保留 `previous_commit`/
   `previous_sha256`/`previous_bytes` 字段记录原 `ecd1e125` 快照。
   *（2026-12-12 历史注记：这是当时的锁；当前锁已继续推进到 `e6cb0014`，原 `1c6a23c` 现为
   `previous_commit`。本文其余 `1c6a23c` 行号与结论按历史基线阅读。）*
2. **`budian/patches/*.json` 四个补丁已按新源码重算**：`upstream_commit` 全部为 `1c6a23c…`，
   `mtp-sm120` 的 `original_sha256=2fd8fac1…`、`av-cpu-costs=2fd8fac1…`、两个 AWQ 补丁为 `ea719786…`，
   与 `new/` 树中目标文件实测一致。
3. 本轮独立复核（只读、内存重放，不落盘）：

   | 补丁 | 目标文件存在 | 各 `before` 上下文命中数 | 重放后 SHA256 == `patched_sha256` |
   | --- | --- | --- | --- |
   | `mtp-sm120` | 是 | `[1,1,1,1]`（4 处） | 是 |
   | `av-cpu-costs` | 是 | `[1,1]`（2 处） | 是 |
   | `awq-sm89-chunked` | 是 | `[1,1]` | 是 |
   | `awq-moe-channel` | 是 | `[1,1]` | 是 |

   即：4 个补丁在新树上**上下文唯一匹配、应用后哈希等于声明值**，补丁层不需要再动。
4. Qwen4 的上游事实以 `docs/qwen4-vllm-support.md` **§11（本地快照实测更正）** 为准；本报告只补与 Oryn
   集成点直接相关的增量，不重复考古（见 §4 的少量细化）。

> 锁定状态更正（2026-12-12）：`docs/upstream-lock.json` 与 `upstream/SOURCES.json` 的当前
> `commit` 已是 `e6cb0014…`，`1c6a23c…` 保存在 `previous_commit`。本节 1–3 条是 2026-12-05 对
> `1c6a23c` 的取证记录，保留原文；其后 `av-cpu-costs`、`mtp-sm120` 与三个 `session-kv-*` 补丁清单
> 已指向 `e6cb0014`，两个 AWQ 清单仍记录 `1c6a23c`，本轮未改动补丁或源码。另有一个默认关闭的
> `qwen4-ple-checkpoint-compat` 补丁，用于社区 NVFP4 checkpoint 的打包 PLE 命名/global-scale 兼容，
> 不属于上述 8 条升级待办，详见 [上游补丁说明](../upstream/patches/README.md)。

---

## 1. 结论

- **升级本身已完成，无需回退，也没有"必须先等等"的硬阻塞。** 快照、锁定、补丁清单三者在
  `1c6a23c` 上自洽。
- **取证时剩余必改 8 条，涉及 7 个文件**：其中 5 条 P0（升级后一旦走到对应路径就会抛异常或静默失效），
  3 条 P1（门禁/校验/参数正确性，不修则预检结论或启动参数失真）。
  另有 1 条（`budian/model_profile.py` 的 `engine_support` 假阳性）在取证期间**已由并行改动修好**，
  仅作为记录保留在 §5⑦，不再计入待办。
  明细见 §5；第一批建议改 `budian/rtx_kernels.py`、`budian/session_kv_manager.py`、`budian/runtime.py`
  这三个运行期 P0 文件。**2026-12-12 复核：8 条均已落地（§5.1），当前只剩下 GPU 实机验证。**
- **真正的阻塞只有"无 GPU 无法实机验证"这一条外部约束**（见 §6），不是代码层面无法推进。
- 与升级收益直接相关：新树已包含 `qwen4_moe` 的 HF 架构别名与 config 适配、`qwen4` tool/reasoning parser
  注册键、Qwen4 MTP 归一化、QSA 的 `nvfp4` KV dtype 白名单——这些在旧树 `ecd1e125` 上要么缺失、要么按
  §11 的说法是"实验性 qwen4_exp 已存在但缺 HF 别名"。Oryn 侧真正吃到这些能力的门禁是
  `budian/model_profile.py` 的 engine 探测——它在取证起点是**假阳性**（命中旧树就有的
  `models/qwen4_exp`），但工作区当前版本已改为 registry/适配层/parser 注册键判据（§2 #13、§5⑦），
  这一点已不再是待办。

---

## 2. Oryn 集成点逐条比对

"动作"只有三类：**无需改**（old/new 均成立且契约不变）、**必须改**（new 树上会失败/失真）、
**pending**（代码上无法离线判定，需实机）。行号均指当前工作区文件。

### 2.1 Python 导入与符号契约

| # | Oryn 位置 | 上游路径 / 符号 | old 状态 | new 状态 | 动作 |
| --- | --- | --- | --- | --- | --- |
| 1 | `budian/vllm_quant.py:5-15`（12 条 import） | `quantization.base_config.QuantizationConfig`、`mxfp4.Mxfp4MoEMethod`、`modelopt.{ModelOptMxFp8Config,ModelOptMxFp8FusedMoE,build_linear_method}`、`linear.{LinearBase,UnquantizedLinearMethod}`、`fused_moe.UnquantizedFusedMoEMethod`、`fused_moe.routed_experts.RoutedExperts`、`vocab_parallel_embedding.ParallelLMHead`、`layers.attention.Attention`、`quantization.fp8.{Fp8Config,Fp8KVCacheMethod}` | 全部存在 | 全部存在（`attention` 仍是包，`attention/attention.py:256` 定义 `Attention`） | 无需改 |
| 2 | `budian/vllm_quant.py:21-23` | `ModelOptMxFp8Config(True, None, [])`；`Fp8Config(is_checkpoint_fp8_serialized=True)` | ctor `(is_checkpoint_mxfp8_serialized, kv_cache_quant_algo, exclude_modules)` | ctor 新增第 4 参 `moe_quant_algo: str | None = None`（`modelopt.py:1307`，**有默认值**）；`Fp8Config` 签名逐字未变（`fp8.py:95-102`） | 无需改（3 个位置参数仍兼容） |
| 3 | `budian/vllm_quant.py:46` | `isinstance(layer, Attention)` | `Attention.__init__` 16 参 | 新增 `query_pre_quantized: bool = False`（`attention/attention.py:286`，有默认值）；Oryn 只做 `isinstance`，不构造 | 无需改 |
| 4 | `budian/rtx_vllm_linear.py:2-6,12-17` | `envs`、`ModelOptLinearMethod`、`register_weight_loader_v2_supported_method`、`expose_input_quant_key`、`Mxfp8LinearLayerConfig`、`mxfp8.{marlin,b12x,flashinfer}` 三个 Kernel 类 | 全部存在 | 全部存在；`Mxfp8LinearLayerConfig` 新增 `bmm_batch_size=None`、`activation_quant_key=kMxfp8Dynamic` 两个**带默认值**字段（`Mxfp8LinearKernel.py:28-30`）；三个 Kernel 的 `is_supported(cls, compute_capability=None)` / `can_implement(cls, c)` 签名未变 | 无需改 |
| 5 | `budian/rtx_kernels.py:19-20,34-40` | `config.get_current_vllm_config_or_none`、`envs.VLLM_BATCH_INVARIANT`、`fused_moe.modular_kernel`、`oracle.mxfp4.{Mxfp4MoeBackend,backend_to_kernel_cls}`、`mxfp4.Mxfp4MoEMethod`、`quant_utils.kMxfp4Static` | 全部存在 | 全部存在；`Mxfp4MoeBackend` 的 `MARLIN / BATCHED_MARLIN / B12X_MXFP4_BF16 / FLASHINFER_CUTLASS_MXFP4_BF16` 四个成员均在新枚举中（`oracle/mxfp4.py:155-168`） | 无需改（导入层） |
| 6 | `budian/rtx_kernels.py:64-66` | `method.is_k3_situ_aiter or method.is_k3_situ_int4_gfx942` | 两个属性都在（`mxfp4.py:555-556`） | **`is_k3_situ_int4_gfx942` 已删除**，只剩 `is_k3_situ_aiter`（`mxfp4.py:531-539`） | **已改（软件）**：改为 `getattr` + `int4_gfx942_state`；无 GPU 验证（§5.1①） |
| 7 | `budian/rtx_kernels.py:87-92` | `kernels.linear._get_linear_backend`、`modelopt.resolve` | 存在 | 存在，签名未变 | 无需改 |
| 8 | `budian/session_kv_spec.py:22,29-38` | `vllm.v1.kv_offload.cpu.spec.CPUOffloadingSpec`；`class SessionKVOffloadingSpec(CPUOffloadingSpec)` + `get_manager()` | 存在，`get_manager()` 无参 | 存在，`get_manager()` 签名不变；`factory.py` 仍支持 `spec_module_path` + `getattr(spec_module, spec_name)` | 无需改（本文件） |
| 9 | `budian/session_kv_manager.py:185-190` | `prepare_store(self, keys, req_context)` → `native.prepare_store(tuple(keys), req_context)` | native `prepare_store(keys, req_context)`（`cpu/manager.py:256`） | native 变为 `prepare_store(keys, req_context, trigger=…)`（`cpu/manager.py:305`），调度器以关键字 `trigger=` 调用（`offloading/scheduler.py:232`） | **已改（软件）**：按 native 签名转发 `trigger=`；真实 connector 行为 pending（§5.1②） |
| 10 | `budian/session_kv_manager.py:173-196`、缺 `on_step_end`/`commit_hits` | `complete_load` / `complete_store` 覆写 | native 由调度器直接调用（old `scheduler.py:2085-2087`） | 调度器不再直接调 `complete_load/complete_store`，改成 `commit_hits`（`scheduler.py:1068,1255`）+ `manager.on_step_end(StepEndContext(...))`（`scheduler.py:1787,1796`）；native 在 `on_step_end` 内部收尾（`cpu/manager.py:613-624`）。wrapper 的覆写被 native 的 `self.complete_*` 绕过，且 `complete_store` 新签名要求 `trigger=`/`success=` | **已改（软件）**：新增 `commit_hits`/`on_step_end` 适配；真实记账与释放 pending（§5.1③） |
| 11 | `budian/av_cpu.py:36-67` | `vllm.v1.worker.gpu.spec_decode.adaptive_verification`；`AdaptiveVerificationManager.get_num_tokens`；模块级 `np`；manifest 哈希门禁 | 文件存在；`get_num_tokens` 源码含 `np.cumprod(...)` | 文件存在；`get_num_tokens` 签名 `(self, num_tokens_per_req, draft_tokens)` 未变（`adaptive_verification.py:407`），`np.cumprod` 仍在（`:435`）；模块级 `import numpy as np` 仍在（`:9`）；重算后 `original_sha256=2fd8fac…` 与新树一致 | 无需改（依赖已重算的 manifest） |
| 12 | `budian/backend_cache.py:41-57` | `vllm.entrypoints.serve.dev.cache.api_router.{reset_prefix_cache,reset_mm_cache,reset_encoder_cache}`；`api_router.py` 中 `"success": bool(success)` | 存在 | 三个 handler 与其签名逐字未变（`api_router.py:16-63`）；`engine_client` 仍依赖 `request.app.state.engine_client`；dev 路由仍由 `envs.VLLM_SERVER_DEV_MODE` 守卫（`launchers/api_server/routers.py:46-49`） | 无需改 |
| 13 | `budian/model_profile.py`（`engine_support`，经 `budian/service_profile.py:44-66` 调用） | engine 探测：旧判据 markers `(parser/qwen4.py, models/qwen4_exp, model_executor/models/qwen4_exp.py)`；新判据为 registry 键 `Qwen4MoeForConditionalGeneration` + `transformers_utils/config.py` 的 `qwen4_moe` 适配 + `tool_parsers/__init__.py`/`reasoning/__init__.py` 的 `"qwen4"` 注册键 | 旧判据在**两棵树都返回 True**（`models/qwen4_exp` 旧树就有）→ 假阳性 | 新判据在旧树 `qwen4_moe_alias=False`、新树全 True，区分正确 | **已修复**（取证期间该文件被并行改写为 registry/适配层判据；工作区当前代码即为修好后的版本，见 §5⑦ 记录） |
| 14 | `budian/speculation.py:298-338` | `model_executor/models/registry.py` + `config/speculative.py` 文本契约；`_MTP_LOADERS['qwen4_moe']=('qwen4_exp','Qwen4ExpMTP')` | `source_family_support('qwen4_moe')=False`（registry 有 `Qwen4ExpMTP` 但 `config/speculative.py` 无 `qwen4_exp` 族名） | `=True`（registry `Qwen4ExpMTP` :787；`config/speculative.py:1069-1087` 归一化 `qwen4_exp→qwen4_exp_mtp`；`_module_locations` 能解析 `vllm.models.qwen4_exp` 包路径） | 无需改（升级后探测自然转正，已实测） |
| 15 | `budian/speculation.py:223-233` | `config/speculative.py` 的 `enable_adaptive_verification` 字段、`spec_decode/speculator.py` 的 `OnlineAcceptanceEstimator`/`use_acceptance_estimator`、`adaptive_verification.py` 存在性 | 全部成立 | 全部成立（`tools/audit.py` 的 `source_support` 在新树返回 PASS） | 无需改 |
| 16 | `budian/upstream_patches.py:12-64` + `budian/patches/*.json` | patch manifest 机制：单文件、哈希门禁、`replacements` 唯一匹配 | 4 个 manifest 对应 `ecd1e125` | 已按 `1c6a23c` 重算；4 个补丁上下文 `[1,…]` 唯一命中且重放哈希 = `patched_sha256`（§0.3） | 无需改（已重算并复核） |
| 17 | `tools/validate_installed.py:88-89,116` | `vllm.general_plugins` entry point 组、`budian.vllm_plugin:register` | 成立 | 组名仍是 `DEFAULT_PLUGINS_GROUP="vllm.general_plugins"`（`vllm/plugins/__init__.py:18`）；`pyproject.toml` 该组仍存在 | 无需改 |
| 18 | `tools/audit.py:16-118`（`source_contract`） | 24 条上游源码字面量契约（取证时为 25 条） | 25/25 PASS | **22/25 PASS，3 FAIL**：`ModelOptMxFp8Config` 参数表、MXFP4 `is_k3_situ_int4_gfx942`、offloading `manager.complete_load(` 调用点 | **已改（工具）**：契约已更新；本轮在 `e6cb0014` 归档复跑 24/24（源码契约，非 GPU，§5.1⑥） |
| 19 | `tools/validate_cache_cpu.py:27-41` | `vllm/entrypoints/serve/dev/cache/api_router.py` 的 `{engine_client,reset_prefix_cache,reset_mm_cache,reset_encoder_cache}` | 成立 | 成立（同名、同 AST 结构） | 无需改 |
| 20 | `tools/validate_adaptive_cpu.py:11-24` | 从 `adaptive_verification.py` 抽 `_assign_draft_token_budget`、`build_cost_tables_from_curves`、`get_num_tokens` 在 CPU 上执行 | `_assign_draft_token_budget` 是纯 torch 函数（old `:46`） | 已改名 `assign_draft_token_budget`（new `:128`）并变成 **Triton kernel 启动器**（`_assign_draft_token_budget_kernel`，new `:60`），无法在无 GPU/CPU 上执行；`build_cost_tables_from_curves`（new `:163`）与 `get_num_tokens` 未变 | **已改（工具）**：分配器识别为 Triton 启动器并转为 pending，CPU 可执行项保留（§5.1⑤） |
| 21 | `budian/gateway.py:177`、`budian/performance.py:18`、`budian/admission.py:40`、`tools/gpu_session_kv_check.py:13-15` | Prometheus 指标名：`vllm:kv_cache_usage_perc` / `vllm:prompt_tokens`(+`_total` 导出后缀) / `vllm:generation_tokens` / `vllm:kv_offload_{store,load}_bytes` / `vllm:kv_offload_allocation_failure` | 同名 | 同名（`v1/metrics/loggers.py:634,762,813`；`kv_transfer/.../offloading/metrics.py:42-55`） | 无需改 |

### 2.2 运行期 argv / env（`budian/runtime.py:111-197`、`budian/runtime.py:96-108`）

逐项在 `new/vllm` 中定位注册点（`engine/arg_utils.py`、`entrypoints/common/cli_args.py`、`config/*.py`）：

| # | Oryn 传参 | old | new | 动作 |
| --- | --- | --- | --- | --- |
| 1 | `--model/--served-model-name/--host/--port/--dtype/--max-num-seqs/--tensor-parallel-size/--gpu-memory-utilization` | 有 | 有（`arg_utils.py:994` 等） | 无需改 |
| 2 | `--max-model-len`，取值 `-1` 或 `auto`（`runtime.py:122-124`） | `-1` 合法；旧树无 `auto` 别名（`ModelConfig.max_model_len: int = Field(..., ge=-1)`） | `config/model.py:275` 同为 int；auto-fit 由 `original_max_model_len == -1` 触发（`v1/core/kv_cache_planning.py:1438,1671`）。**审计更正（task-8）**：新树 CLI 层其实接受 `auto` 并映射为 `-1`（`engine/arg_utils.py:406-408` `human_readable_int_or_auto`） | **已改（保持）**：Oryn 传规范的 `-1`，不依赖别名；该 item 从「真错误」降级为「规范化」 |
| 3 | `--kv-cache-dtype` | 有 | 有（`config/cache.py:249`，取值集合扩展，见 §4） | 已改：族级门禁在运行期预检（见 §5⑨） |
| 4 | `--no-enable-log-requests` | 由 `--enable-log-requests` 的 BooleanOptionalAction 派生（`arg_utils.py:3344` 附近） | 同 | 无需改 |
| 5 | `--trust-remote-code`、`--language-model-only`、`--limit-mm-per-prompt`、`--mm-processor-cache-gb` | 有 | 有 | 无需改 |
| 6 | `--disable-flashinfer-autotune`（`runtime.py:142-146`） | **未在 argparse 字面注册**（全树仅 `model_executor/warmup/kernel_warmup.py` 的帮助文本提到） | 新树 `FlexibleArgumentParser` 把 `BooleanOptionalAction` 注册为 `EnableDisableAction`（`utils/argparse_utils.py:120-145,179`），`--enable-flashinfer-autotune`（`arg_utils.py:1917`）因此派生 `--disable-flashinfer-autotune` 反义别名；API server 使用该 parser（`entrypoints/launchers/api_server/entry.py:218`） | **无需改（已验证有效）**：Oryn 保留原 flag；`tests/test_qwen4_serve.py` 增加 AST 静态审计 |
| 7 | `--attention-config.indexer_kv_dtype`（`runtime.py:147-152`） | 点号参数由 `FlexibleArgumentParser` 预展开为 `--attention-config '<json>'`（`utils/argparse_utils.py` 中 `key, *keys = processed_arg.split(".")`） | 机制逐字未变；`AttentionConfig.indexer_kv_dtype` 字段在（`config/attention.py:108`） | 无需改 |
| 8 | `--kv-transfer-config`、`--speculative-config`、`--compilation-config`、`--middleware`、`--enable-auto-tool-choice`、`--tool-call-parser`、`--reasoning-parser`、`--attention-backend`、`--moe-backend`、`--cudagraph-capture-sizes`、`--enable-chunked-prefill`、`--enforce-eager`、`--max-num-batched-tokens`、`--quantization`、`--enable-prefix-caching`/`--no-enable-prefix-caching` | 有 | 有（`moe-backend` 另见 `config/kernel.py`；`--moe-backend` 仍由 arg_utils 暴露） | 无需改 |
| 9 | env `VLLM_USE_RUST_FRONTEND`（`runtime.py:106-108`） | `envs.py` 有 | 有（`envs.py` 8 处引用） | 无需改 |
| 10 | env `VLLM_USE_V2_MODEL_RUNNER`（`speculation.py:124,204-205,217`） | vLLM 支持该 env，`envs.py:311,2147` | **已被上游移除**：Model Runner V1 删除，`platforms/interface.py:1693-1705` 对 `=1` 只打印"redundant"警告、对其它值抛 `ValueError`；该名不再在 `envs.environment_variables` 中 | **已改（软件）**：不再要求/写入 `=1`；显式 `0` 仅作为关闭 adaptive 的执行覆盖（§5.1⑧） |
| 11 | env `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` | `envs.py` 有 | 有（`envs.py:69,1159`） | 无需改 |
| 12 | env `VLLM_SERVER_DEV_MODE` / `VLLM_PLUGINS` / `VLLM_API_KEY` / `VLLM_DISABLED_KERNELS` / `VLLM_BATCH_INVARIANT` | 有 | 有（各 3-4 处引用） | 无需改 |
| 13 | Oryn 自有 env `ORYN_*` / `BUDIAN_*` | Oryn 侧消费 | 不涉上游 | 无需改 |

汇总：argv 层 `--max-model-len` 传 `-1` 是规范化而非修错（task-8 审计更正：新树 CLI 接受 `auto` 别名并映射 `-1`，`arg_utils.py:406-408`）；`--disable-flashinfer-autotune` 是 `EnableDisableAction` 从 `--enable-` 派生的有效反义别名（静态审计见 §6.4）；env 层 `VLLM_USE_V2_MODEL_RUNNER` 已失效。

---

## 3. 上游破坏性变更清单（file:line 证据）

> 行号取 new 树；old 侧给对照。

1. **`Mxfp4MoEMethod` 删除 `is_k3_situ_int4_gfx942`**
   `vllm/model_executor/layers/quantization/mxfp4.py:531-539`（new）只保留 `self.is_k3_situ_aiter`；
   旧 `:555-556` 有 `is_k3_situ_aiter`、`is_k3_situ_int4_gfx942` 两个属性。gfx942 的 int4 判定被合并进
   `_use_k3_situ_aiter()`。
2. **KV offloading manager 协议变更（`prepare_store` 新增 `trigger`，收尾改走 `on_step_end`）**
   - `vllm/v1/kv_offload/cpu/manager.py:305` `prepare_store(keys, req_context, trigger=…)`
   - `:292` `complete_load(...)`、`:491` `complete_store(..., trigger=…, success=…)`
   - `:613-624` 新增 `on_step_end(StepEndContext) -> StepResult`，在内部按 `transfer.trigger is None`
     分派 `complete_load` / `complete_store`
   - `:592` `on_schedule_end(...) -> bool`
   - 旧对照：`old/.../cpu/manager.py:209,243,256,370`，无 `on_step_end`
3. **offloading 调度器不再直接调 `manager.complete_load/complete_store`**
   `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py:1068,1255`（`commit_hits`）、
   `:1352`（`prepare_load`）、`:1608`（`on_request_finished`）、`:1621`（`on_schedule_end`）、
   `:1787,1796`（`on_step_end(StepEndContext)`）；旧 `:2002,2085-2087,2125`。
4. **自适应验证 CPU 预算函数改名 + 换成 Triton kernel**
   `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:60`（`_assign_draft_token_budget_kernel`）、
   `:128`（`assign_draft_token_budget`，第 5 参由 `num_steps` 变为 `survival` scratch 张量，步数改从
   `confidence_probs.shape[1]` 取）；旧 `:46`（纯 torch 的 `_assign_draft_token_budget(…, num_steps)`）。
5. **`record_confidences` 重写（MTP 非阻塞 D2H 补丁的上下文基准已变）**
   `adaptive_verification.py:240`（`_copy_stream = new_d2h_stream(device)`，旧 `torch.cuda.Stream`）、
   `:289`（`_copy_events` 改为按 `num_slots = max(2, max_concurrent_batches)` 的 ring，旧固定 2）、
   `:296`（`_pending_resets: list[list[int]]` 按槽位分桶，旧单一 list）、
   `:387`（`ready_idx = (self._stale_idx + 1) % len(...)`，旧 `^ 1`）、`:389-395`（先同步再换槽）、
   `:397`（`_confidence_probs[...]` 赋值移到换槽之后，旧 `:272` 在换槽之前）。
   → `budian/patches/mtp-sm120.json` 的 4 处上下文已随上游重写全部重算（现状见 §0.3）。
6. **`VLLM_USE_V2_MODEL_RUNNER` 从受支持 env 移除**
   `vllm/platforms/interface.py:1688-1705`：`validate_environ()` 对 `=1` 只告警（"redundant"），
   对其它值直接 `raise ValueError("... Model Runner V1 has been removed")`；`envs.py` 不再注册该变量。
   （`fail_on_environ_validation` 默认 `False`，见 `arg_utils.py:874`，故不会因"未知 VLLM_ 变量"失败。）
7. **`ModelOptMxFp8Config.__init__` 增加 `moe_quant_algo`**
   `vllm/model_executor/layers/quantization/modelopt.py:1307`，默认 `None`；旧 3 参仍兼容。
   影响的是 `tools/audit.py` 的**精确参数表**契约，不是 Oryn 运行时代码。
8. **`Attention.__init__` 增加 `query_pre_quantized`**
   `vllm/model_executor/layers/attention/attention.py:286`，默认 `False`；Oryn 不构造该层，无影响。
9. **`max_model_len` 的配置层是 int**（`vllm/config/model.py:275` `Field(default=None, ge=-1)`）；自动匹配由
   `original_max_model_len == -1` 触发（`v1/core/kv_cache_planning.py:1438,1671`）。**审计更正（task-8）**：CLI 层
   `--max-model-len` 接受人类可读 `auto` 并映射为 `-1`（`engine/arg_utils.py:406-408` `human_readable_int_or_auto`），
   因此传 `auto` 并不会启动失败；Oryn 仍统一传规范的 `-1`。Qwen4 profile 的 `max_model_len_auto=True`
   让这条路径第一次被真正走到。
10. **`qwen4_exp` 包重排（§11 已记录，此处只列与"按文件名探测"相关的部分）**
    新树删除 `common/qsa_cache.py`、`amd/indexer_qsa.py`、`nvidia/indexer_qsa.py`；新增
    `common/qsa.py`、`common/qsa_indexer.py`、`amd/qsa_indexer.py`、`nvidia/qsa_indexer.py`、
    `nvidia/qsa_hisparse.py`、`nvidia/host_staged_embedding.py`、`nvidia/mega_moe.py`、
    `nvidia/ops/qsa_{flashinfer,fp8,nvfp4}.py`、`nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py`。
    → 任何按文件名/路径假设的探测都会假阴性；Oryn 当前只有 `model_profile.engine_support` 属于这一类（§2 #13）。
11. **`vllm/parser/qwen4.py` 为新增文件**（旧树 `parser/` 下只有 `qwen3.py`）；tool/reasoning 的**注册键**是
    `"qwen4"`（`tool_parsers/__init__.py:225`、`reasoning/__init__.py:176`），实现文件名为
    `qwen4_engine_tool_parser.py` / `qwen4_engine_reasoning_parser.py`。
12. **依赖区间**：`requirements/common.txt:11` `transformers >= 5.16.1, < 5.21.0` → `< 5.26.0`（下界不变）；
    其余 torch/torchvision/torchcodec 差异与新增 `requirements/kv_connectors_rocm.txt` 见 §11。

---

## 4. 与 `docs/qwen4-vllm-support.md` 的关系与两处细化

§11 的结论（旧快照已含实验性 `qwen4_exp`；新快照真正增量是 `Qwen4MoeForConditionalGeneration` 别名 +
`transformers_utils/config.py` 的 `qwen4_moe` 适配；parser 注册键 `qwen4`；依赖 diff；`qwen4_exp` 目录重排；
KV dtype 新增 nvfp4 系列）本轮在新树逐条复核成立，本文直接引用，不重复考古。与 Oryn 集成面直接相关的补充/细化：

1. **`registry.py` 别名位置**：`new/.../model_executor/models/registry.py:652-655`
   `"Qwen4MoeForConditionalGeneration": ("vllm.models.qwen4_exp", "Qwen4ExpForConditionalGeneration")`；
   `Qwen4ExpForConditionalGeneration` 在 `:648-651`、`Qwen4ExpForCausalLM` 在 `:116-119`、
   `Qwen4ExpMTP` 在 `:787`。旧树对应 `:117-119 / 619-621 / 734`，**没有** `Qwen4Moe*` 别名。
2. **`config.py` 适配位置**：`new/vllm/transformers_utils/config.py:447-456`，把 `qwen4_moe` 及各 section
   改写成 `qwen4_exp*`；旧树该文件**无任何 `qwen4` 字样**。
3. **关于 "`parser/qwen4.py` 路径探测会假阴性" 的修正**：`vllm/parser/qwen4.py` 在新树**确实存在**
   （共享语法模块，"Qwen3 grammar with Qwen4's protocol rules"），所以"路径探测一定假阴性"只对
   `parser/qwen4_engine_*.py` 这类实现文件成立；对目录/包级探测，
   **真正的缺陷是假阳性**——`vllm/models/qwen4_exp` 在**旧树也存在**，于是
   `budian/model_profile.py:465-476` 用 `(parser/qwen4.py, models/qwen4_exp, model_executor/models/qwen4_exp.py)`
   做 `any()` 时，在 `ecd1e125` 和 `1c6a23c` 上都返回 `provides_support=True`（本轮实测：旧树 `[False, True, False] → True`，
   新树 `[True, True, False] → True`）。正确判据必须是 **registry 键/别名**（`Qwen4MoeForConditionalGeneration`）
   或 `transformers_utils/config.py` 的 `qwen4_moe` 适配分支，而不是路径存在性。
4. **MTP/AV 相关的上游事实（与 Oryn 行为耦合）**：
   - `MTPModelTypes` 含 `"qwen4_exp_mtp"`（`config/speculative.py:90`）；归一化分支 `:1069-1087`；
   - `MTPSpeculatorConfig.supported_options` 含 `index_share_for_mtp_iteration`
     （`v1/worker/gpu/spec_decode/mtp/config.py:21-22`），Oryn 在 `speculation.py:180-185` 传该键 → 合法；
   - QSA 的 `supported_kv_cache_dtypes = ["auto","bfloat16","fp8","fp8_e4m3","nvfp4"]`
     （`models/qwen4_exp/nvidia/qsa.py:374-381`），**不含 `fp8_e5m2`**；
   - `--kv-cache-dtype nvfp4` 的 QSA 守卫按架构名判定（`qsa.py:738-740`），依赖
     `Qwen4MoeForConditionalGeneration` 这个 architecture 字符串——旧树没有该别名，新树才有；
   - `--attention-config.indexer_kv_dtype` 仍是 `AttentionConfig` 字段（`config/attention.py:108`），
     Oryn 的点号传参机制未变。

---

## 5. Oryn 侧最小改动集（按文件）

> 基线说明：本报告的分析基线是"锁定/补丁已升级到 `1c6a23c`、Oryn 代码尚未适配"的状态。取证期间
> 团队并行改动了 `budian/runtime.py`、`budian/speculation.py`、`budian/config.py` 等文件（其中
> `budian/model_profile.py` 已被整体改写）。我逐项复查了工作区当前代码：**取证时下列 8 条仍然存在**，
> ⑦ 已落地。最终以完整 diff 为准，勿把本表当成"已修复清单"。

**取证时剩余待办：8 条 / 7 文件**（P0 5 条、P1 3 条），另有 1 条已落地（⑦）。
这是**取证时**的清单；当前软件落地状态以下表为准。下面的 ①–⑨ 原文保留当时的分析与建议。

### 5.1 2026-12-12 复核：8 条当前状态

| 项 | 当前代码证据 | 状态 | 仍缺 |
| --- | --- | --- | --- |
| ① `rtx_kernels` 属性删除 | `budian/rtx_kernels.py:15-40` 的 `int4_gfx942_state()` 用 `hasattr`/`getattr` 探测；`:86` 不再直接读取 `is_k3_situ_int4_gfx942`；`tests/test_rtx_kernels.py::RtxKernelTests::test_new_engine_without_gfx942_symbol_degrades_with_reason` | **已落地（软件）** | SM120/AITER 实机分支未运行 |
| ② `prepare_store(trigger=)` | `budian/session_kv_manager.py:418-437` 按 native 签名转发关键字参数；`tests/test_session_kv_manager.py::StepProtocolTests::test_prepare_store_requires_and_forwards_the_keyword_trigger` | **已落地（软件）** | 真实 offloading connector 下的调用序列 |
| ③ `commit_hits`/`on_step_end` | `budian/session_kv_manager.py:357-377,463-486`；测试 `test_commit_hits_records_only_committed_keys`、`test_on_step_end_completes_load_and_store_transfers`、`test_step_protocol_requires_commit_hits_and_on_step_end` | **已落地（软件）** | 真实会话命中计数、enforce 释放与晚到传输 |
| ④ `--max-model-len` | `budian/runtime.py:179-184` 固定传 `-1`，注释明确没有 `auto` 取值；`tests/test_qwen4_serve.py::Qwen4CommandTests::test_auto_fit_context_mounts_minus_one_and_skips_attention_backend` | **已落地（软件）** | 真实 Qwen4 显存 auto-fit 行为 |
| ⑤ CPU 校验目标函数 | `tools/validate_adaptive_cpu.py::allocator_plan` 将 Triton 启动器标为不可 CPU 执行并生成 pending；`tests/test_core.py::AdaptiveCpuToolTests::test_renamed_triton_allocator_is_reported_as_pending_verification` | **已落地（工具）** | Triton kernel 的 GPU 数值/顺序 |
| ⑥ `tools/audit.py` 契约 | `tools/audit.py:19` 期望含 `moe_quant_algo`；`:38` 只要求 `is_k3_situ_aiter`；`:102-105` 断言 `commit_hits`/`on_step_end`/`on_schedule_end`/`prepare_load` | **已落地（工具）** | 无；本轮已在 `e6cb0014` 归档复跑 24/24（源码契约，非 GPU） |
| ⑧ `VLLM_USE_V2_MODEL_RUNNER` | `budian/speculation.py:124-131,214-218` 不再要求或写入 `=1`；仅把显式 `0` 当作“关闭 adaptive”的执行覆盖；`tests/test_speculation.py::SpeculationTests::test_qwen4_adaptive_is_family_owned_and_not_v2_env_dependent` | **已落地（软件）** | 真实引擎是否接受/忽略该 env 仍需实机确认 |
| ⑨ KV dtype 族级收紧 | `budian/runtime.py:119-170` 对 Qwen4 的 `fp8_e5m2` 在 argv 回落 `fp8`，并由 `qwen4_precision_problems` 在 preflight/直启前阻断；`tests/test_qwen4_serve.py::Qwen4CommandTests::test_qwen4_qsa_rejects_fp8_e5m2_before_launch` | **已落地（软件）** | QSA 实机 KV 布局与数值 |

另：§2.2 #6 的 `--disable-flashinfer-autotune` 已静态核实为固定 CLI 的合法负别名（`EnableDisableAction`），真实进程启动仍为 `pending_verification`。

结论：8 条不再需要按“未修的运行期 P0”处理；**不得**据此宣称 GPU 路径、Qwen4 精度、会话回收或性能已验收。

### P0（运行期会异常或静默失效，先改这三个文件）

**① `budian/rtx_kernels.py:65` — 属性已删除**
```python
# 现状
if method.is_k3_situ_aiter or method.is_k3_situ_int4_gfx942:
# 改为（新上游只保留一个属性，gfx942 int4 判定已并入 _use_k3_situ_aiter）
if method.is_k3_situ_aiter:
```
同时删掉 `make_mxfp4_method` 里对该属性的任何注释/期望（若有）。

**② `budian/session_kv_manager.py:185-190` — 转发新 `trigger` 形参**
```python
def prepare_store(self, keys, req_context, trigger=None):
    return self._native.prepare_store(tuple(keys), req_context, trigger=trigger)
```

**③ `budian/session_kv_manager.py:173-196` — 对齐新的收尾协议**
- 覆写 `on_step_end(self, context)`：先 `result = self._native.on_step_end(context)`，再按
  `context.transfers` 与 `transfer.trigger is None` 分别触发会话层的 load/store 收尾（等价于原先在
  `complete_load/complete_store` 里的记账），最后返回 `result`；
- `complete_store` 签名补 `trigger=…, success=…` 并转发；
- `commit_hits(...)` 覆写并把会话命中计数接到 native 的 `commit_hits`（`scheduler.py:1068,1255` 是新调用点），
  否则 `lookup` 期间的计数与真正提交的命中会对不上；
- 保持 `on_schedule_end(context) -> bool` 的返回透传（native 已改成返回 `bool`，见 `cpu/manager.py:592`）。

**④ `budian/runtime.py:122-124` — `--max-model-len` 不能传 `auto`**
```python
max_model_len = '-1' if config.auto_fit_context else str(config.max_model_len)
if config.auto_fit_context and declared is not None and declared.max_model_len_auto:
    max_model_len = '-1'   # 上游以 original_max_model_len == -1 触发 auto-fit，没有 "auto" 取值
```

**⑤ `tools/validate_adaptive_cpu.py:14-24` — CPU 校验目标函数已改**
`_assign_draft_token_budget` 已不存在（改为 `assign_draft_token_budget` + Triton kernel，`new :60,:128`），
`build_cost_tables_from_curves`（`new :163`）与 `get_num_tokens` 不变。建议：只保留后两者的 CPU 执行；
分配逻辑改为在新树 `assign_draft_token_budget` 的**纯 Python/Triton 之外**无法 CPU 复现，
把该项从 `required` 改为 `pending_verification`（无 GPU 不得声称通过），或对 Triton kernel 只做静态结构检查
（确认 `confidence_probs.shape[1]` 驱动 `NUM_STEPS`、`survival` 为 scratch）。

### P1（门禁/校验/参数正确性；⑥⑧ 取证时待办，2026-12-12 复核已落地；⑦⑨ 已落地仅记录）

**⑥ `tools/audit.py:16-118`（`source_contract`）— 3 条契约过期**
| 契约项 | 旧期望 | 新期望（实测） |
| --- | --- | --- |
| `ModelOptMxFp8Config` 参数 | `['is_checkpoint_mxfp8_serialized','kv_cache_quant_algo','exclude_modules']` | 追加 `'moe_quant_algo'`（`modelopt.py:1307`） |
| MXFP4 选择属性 | 含 `self.is_k3_situ_int4_gfx942` | 只保留 `is_k3_situ_aiter`（`mxfp4.py:531-539`） |
| offloading 回调 | 断言 `self.manager.complete_load(` / `complete_store(` 在调度器里 | 改为断言 `self.manager.commit_hits(`、`self.manager.on_step_end(`、`self.manager.on_schedule_end(`、`self.manager.prepare_load(`（`scheduler.py:1068/1621/1787/1352`） |

**⑦ `budian/model_profile.py` — `engine_support` 判据（已落地，仅记录）**
本报告取证时该函数还在用路径 markers `(parser/qwen4.py, models/qwen4_exp, model_executor/models/qwen4_exp.py)`
做 `any()`，在旧树 `ecd1e125` 和新树 `1c6a23c` 上**都**返回 `provides_support=True`（旧树命中
`models/qwen4_exp`），即门禁形同虚设。工作区当前版本已改为解析
`model_executor/models/registry.py`（要求 `Qwen4MoeForConditionalGeneration` / `vllm.models.qwen4_exp`）、
`transformers_utils/config.py` 的 `qwen4_moe` 适配、以及 `tool_parsers/__init__.py`、
`reasoning/__init__.py` 的 `"qwen4"` 注册键——与 §4.3 结论一致，无需再改；保留此条仅为记录
"为什么不能按文件路径探测 Qwen4"。

**⑧ `budian/speculation.py:124,204-205,217` — 移除 `VLLM_USE_V2_MODEL_RUNNER` 依赖**
上游已删除 Model Runner V1（`platforms/interface.py:1693-1705`）：`=1` 只是冗余告警，`!=1` 会抛
`ValueError`。建议：不再向子进程写入该 env（`speculation.py:217` 的 `environment` 字典删除该项）；
把 `selection()` 里的 `env.get('VLLM_USE_V2_MODEL_RUNNER','1') != '1'` 判定和 `plan()` 里的
`raise ValueError(...)` 改为不依赖该变量（V2 runner 现为唯一实现）。

**⑨ `budian/runtime.py` — KV dtype 族级门禁（已落地，仅记录）**
`Config.validate` 继续接受 `{auto,bfloat16,fp8,fp8_e4m3,fp8_e5m2,nvfp4}`，因为配置层没有模型上下文，
而 `fp8_e5m2` 对旧 checkpoint 必须可加载。族级判定放在运行期：QSA 的
`supported_kv_cache_dtypes` 不含 `fp8_e5m2`（`qsa.py:376-382`），所以 `target_kv_dtype` 对 Qwen4
目标把 argv 落到 `fp8`，`qwen4_precision_problems` 同时产生阻断性错误（预检与直接 worker 启动共用）；
非 Qwen4 checkpoint 保留用户显式值。`nvfp4` 的额外几何条件（`head_dim=256`、capability 8.9–12.x、
`Qwen4MoeForConditionalGeneration`）由 `effective_kv_dtype`/`nvfp4_kv_supported` 判定：自动预设无可用
布局时该路径返回 `None` 并阻断，显式 `nvfp4` 落在被拒绝几何时同样阻断。Ada/`auto` 的 INT4 预设没有
可用 KV 布局，继续 fail-closed。`service_profile.profile` 复用同一族级判定（仅硬件无关部分），
`oryn service-plan` 因此不会把被拒绝的 dtype 呈现为可用：`fp8_e5m2` 与 `head_dim≠256` 的 NVFP4
进入 `warnings`、`kv_dtype_policy`，几何同时记录 `requested_kv_cache_dtype`/`dtype_fallback_reason`；
硬件相关的 NVFP4/INT4 门禁仍只在运行期预检。回归测试见 `tests/test_qwen4_serve.py` 的
`test_qwen4_qsa_rejects_fp8_e5m2_before_launch`、
`test_ada_int4_preset_without_a_usable_kv_layout_blocks_preflight`、
`test_explicit_nvfp4_kv_on_rejected_qsa_geometry_blocks_preflight`、
`test_explicit_nvfp4_kv_on_ada_reports_a_kept_request_not_a_fake_fallback` 与
`test_service_plan_reports_the_qwen4_kv_dtype_rejections`。

### 明确"不需要改"的集成点（避免顺手改出回归）

`budian/vllm_quant.py`、`budian/rtx_vllm_linear.py` 的导入与构造、`budian/session_kv_spec.py` 本体、
`budian/av_cpu.py`（依赖已重算 manifest）、`budian/upstream_patches.py` 与 4 个 patch JSON、
`budian/backend_cache.py`、`budian/speculation.py` 的 `source_family_support()`、
`tools/validate_installed.py`、`tools/validate_cache_cpu.py`。文档层面仍有 `ecd1e125` 的历史引用
（`THIRD_PARTY_NOTICES.md`、`docs/architecture.md:76`、`docs/mtp-adaptive-verification.md:56` 等），
属"历史取证记录"，可保留；只有 `docs/upstream-lock.json`/`upstream/SOURCES.json` 需要指向新 commit，
且**已完成**。

---

## 6. `pending_verification` 风险（本机无 GPU / 无已安装 vLLM）

1. `pending_verification` — **所有改动都无法在本机实跑**：没有 `nvidia-smi`/`nvcc`、没有已安装的 vLLM/CUDA
   torch，因此 `budian/*` 的 vLLM 侧代码路径一次都没有 import 过，只做了 AST 契约比对。
2. `pending_verification` — **session KV（`session_kv_manager.py`）改动后的真实行为**：new 的
   `prepare_store(trigger=)`/`on_step_end`/`commit_hits` 组合语义只能在真实 offloading connector 下验证；
   本报告只证明旧签名会 `TypeError`、旧收尾钩子会被绕过。
3. `pending_verification` — **`mtp-sm120`（SM120 非阻塞 D2H）**：manifest 已能应用且哈希一致，但
   `record_confidences` 的 ring/事件语义重写后，新替换块的 CUDA stream/event 顺序、是否仍"不阻塞复制、
   不覆盖 in-flight staging"、以及性能收益，都只能在 SM120 实机验收；CPU 校验不构成证据。
4. **已解除（原 `pending_verification`）— `--disable-flashinfer-autotune` 是有效别名**：静态审计
   `vllm/engine/arg_utils.py:1917` 只字面注册 `--enable-flashinfer-autotune`，但
   `utils/argparse_utils.py:120-145,179` 的 `EnableDisableAction` 把 `--enable-` 映射为 `--disable-`，
   而 API server 用 `FlexibleArgumentParser`（`entrypoints/launchers/api_server/entry.py:218`）
   装载该 action，故 `--disable-flashinfer-autotune` 会被解析为 `enable_flashinfer_autotune=False`。
   Oryn 保留原 flag；
   `tests/test_qwen4_serve.py::test_pinned_vllm_derives_disable_flashinfer_autotune_alias`
   对注册、反义前缀和 parser 类型做静态断言。真实 `vllm serve` 的启动解析仍属 GPU/镜像实机验收，
   不在本机范围内。
5. `pending_verification` — **`--max-model-len -1` auto-fit 在 Qwen4 上的实际行为**（显存不足时下调、
   与 Oryn `auto_fit_context` 的证据环境是否一致）。
6. `pending_verification` — **Qwen4 MTP + adaptive verification**：Oryn 现按族关闭（`speculation.py:191-199`），
   与新树 QSA 的 `UNIFORM_BATCH` cudagraph 声明一致，但"能否开启"仍需实机；`mtp-sm120`/`av-cpu-costs`
   两条实验补丁对 Qwen4 的适用性同样未验证。
7. `pending_verification` — **`session_family_support` 从 False→True 的实测正确性**：本轮只在源码文本上
   （AST 解析 registry + `config/speculative.py`）得到 True，未在真实 engine 进程内加载 Qwen4 checkpoint。
8. `pending_verification` — 依赖升级（`transformers <5.26`、torchvision/torchcodec 等，见 §11）对 Oryn
   其它 CPU 侧代码/测试的影响未在本机跑过（按任务要求未跑全量测试）。
9. `pending_verification` — 4 个补丁"可应用"不等于"可运行"：应用后仍需在匹配工具链上重建/安装 wheel，
   本机未编译 CUDA。

---

## 7. 复现命令（本报告用到的只读检查）

```bash
# 1) 导入符号是否存在（AST，无 import）
python3 - <<'EOF'
import ast, sys; from pathlib import Path
# 每个 (模块, 符号) 在 old/new 树中解析 __init__.py 或 .py 并检查顶层定义
EOF

# 2) 用 Oryn 自己的契约跑两棵树（本轮唯一"官方"判据）
python3 - <<'EOF'
import importlib.util, sys; sys.path.insert(0,'/root/workspace/oryn-ai-cli')
from pathlib import Path
spec = importlib.util.spec_from_file_location('audit','/root/workspace/oryn-ai-cli/tools/audit.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for root in ('/root/workspace/vllm-diff/old','/root/workspace/vllm-diff/new'):
    for r in m.source_contract(Path(root)):
        print(root[-3:], 'PASS' if r['matched'] else 'FAIL', r['symbol'])
EOF
# 结果：old 25/25 PASS；new 22/25 PASS（3 条 FAIL 即 §5⑥）
# 2026-12-12：在 e6cb0014 归档上为 24/24 PASS（契约项数随工具更新为 24）。

# 3) 补丁上下文 + 内存重放哈希（不改任何源码树）
python3 - <<'EOF'
import json, hashlib; from pathlib import Path
new = Path('/root/workspace/vllm-diff/new')
for n in ('mtp-sm120','av-cpu-costs','awq-sm89-chunked','awq-moe-channel'):
    spec = json.loads((Path('/root/workspace/oryn-ai-cli/budian/patches')/f'{n}.json').read_text())
    text = (new/spec['path']).read_text()
    counts = [text.count(i['before']) for i in spec['replacements']]
    applied = text
    for i in spec['replacements']: applied = applied.replace(i['before'], i['after'])
    print(n, counts, hashlib.sha256(applied.encode()).hexdigest() == spec['patched_sha256'])
EOF

# 4) 复核 §5.1 的软件状态与文档引用（只读，不 import vLLM）
python3 tools/check_documented_remaining.py
```

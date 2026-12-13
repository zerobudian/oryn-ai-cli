# Qwen4-35B-A3B 目标模型说明

> 状态：**源码/权重元数据级事实 + 上游 recipe 声明默认值；没有任何 GPU 实测**（2026-12-05）。
> 本文中的"可跑/装得下/上下文上限"都是按声明字段与上游代码门禁推算，真实加载、数值质量、吞吐与显存峰值一律 `pending_verification`。
> 事实来源：本仓库 [模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)（尤其 §11 本地快照实测更正）、[硬件矩阵](qwen4-hardware-matrix.md)；代码以 `budian/model_profile.py`（声明契约）与 `budian/config.py` / `budian/runtime.py` / `budian/speculation.py` / `budian/protocol.py` 为准。

## 1. 一句话

Oryn 的主目标模型从"千问 27B MTP（稠密）"切换为 **`Qwen/Qwen4-35B-A3B`**：MoE 35B 总参 / 3B 激活，40 层 hybrid（30 层 Gated DeltaNet 线性注意力 + 10 层 Qwen Sparse Attention），原生 1,048,576 token 上下文，mRoPE，DSA 式稀疏 indexer，PLE n-gram 表（host offload），1 层 MTP，含视觉编码器（image+video）。

该模型需要 **vLLM main（commit `937ab38` 及之后）或官方 `vllm/vllm-openai:qwen4` 镜像**；截至 2026-12-05 没有任何已发布 tag 包含它（证据 [vLLM 支持取证](qwen4-vllm-support.md) §0/§8）。Oryn 锁定快照已升级到 `1c6a23c270ec8278efe23a0bdec04487c4718e5a`（见 `docs/upstream-lock.json`），源码级 `engine_support` 判定通过（[§11.5](qwen4-vllm-support.md)），但**这不等于已用真实权重启动过**。

## 2. 模型事实摘要

| 项 | 值 | 来源 |
|---|---|---|
| 仓库 / 许可 | `Qwen/Qwen4-35B-A3B`，Apache-2.0 | [模型事实](qwen4-model-facts.md) §2.1/§2.5 |
| 架构 | `Qwen4MoeForConditionalGeneration`；`model_type=qwen4_moe`，`text_config.model_type=qwen4_moe_text` | 同上 §2.1 |
| 参数 | 35B 总参 / 3B 激活（+20B n-gram embedding、+2B MTP） | 同上 §0 |
| 层结构 | 40 层：30 × `linear_attention` + 10 × `full_attention`（每 4 层 1 个 full） | 同上 §3.4 |
| MoE | 256 experts，top-8 路由 + 1 共享专家；`moe_intermediate_size=512`、`shared_expert_intermediate_size=512` | 同上 §3.4 |
| 几何 | hidden 2048、16 Q heads、2 KV heads、head_dim 256、vocab 248320 | 同上 §3.4 |
| 上下文 | `max_position_embeddings=1048576`（原生 1M） | 同上 §3.4 |
| 位置编码 | mRoPE：`mrope_interleaved=true`、`mrope_section=[11,11,10]`、`partial_rotary_factor=0.25` | 同上 §3.4 |
| 稀疏 indexer | `indexer_n_heads=4`、`indexer_kv_heads=1`、`indexer_head_dim=128`、`indexer_compress_ratio=4`、`indexer_budget=2048` | 同上 §3.4 |
| PLE / n-gram | `ple_layer_ids=[2]`、`ngram_size=3`、`ngram_vocab_size_base=10,000,000`、`ple_embed_dim=2048`；默认 offload 到 host RAM | 同上 §3.4；[vLLM 取证](qwen4-vllm-support.md) §7 |
| MTP | `mtp_num_hidden_layers=1`；`mtp: {hybrid: true, layer_types: ["full_attention"], num_hidden_layers: 1}` | [模型事实](qwen4-model-facts.md) §3.4 |
| 视觉 | 27 层 / hidden 1152 / patch 16 / spatial_merge 2；image+video 输入 | 同上 §3.4/§2.4 |
| 官方权重 | 仅 BF16 与 FP8 两个变体；**无官方 4-bit/NVFP4/INT4** | 同上 §5.1；[vLLM 取证](qwen4-vllm-support.md) §5 |
| 协议 | 工具调用 `<tool_call><function=…><parameter=…>`；思考 `<think`…`</think`；`<|im_start|>` 包裹 | [模型事实](qwen4-model-facts.md) §4 |

## 3. 引擎边界（必须先满足才能谈模型）

| 项 | 事实 | 来源 |
|---|---|---|
| 最小上游 commit | `937ab3837e9b19af5e79681c800e3c2edd3920e5`（"[Model] Add Qwen4 MoE"）；之前只有实验性 `Qwen4Exp*`，缺 `qwen4_moe` 注册别名与 config 适配，无法加载该 checkpoint | [vLLM 取证](qwen4-vllm-support.md) §0/§11.1-§11.2 |
| Oryn 锁定快照 | `1c6a23c270ec8278efe23a0bdec04487c4718e5a`（2026-12-05，archive sha256 `46b8237f…41e3`） | `docs/upstream-lock.json` |
| 官方镜像 | `vllm/vllm-openai:qwen4`；recipe 声明 `pip: false`（不能 `pip install vllm` 得到支持） | [vLLM 取证](qwen4-vllm-support.md) §8 |
| 依赖下界 | `transformers >= 5.16.1, < 5.26.0`（需要 `Qwen4ExpConfig`）、`torch == 2.14.0` | 同上 §1.2/§11.4 |
| 引擎支持探测 | `budian/model_profile.py:463 engine_support()`：检查 registry 的 `vllm.models.qwen4_exp` / `Qwen4MoeForConditionalGeneration` 别名、`qwen4_moe` config 适配、`Qwen4ExpMTP`、`qwen4` tool/reasoning 注册键；缺任一项即 `provides_support=False` | 代码 + [§11.5](qwen4-vllm-support.md) |
| Oryn 侧呈现 | `oryn profile`（`budian/cli.py:153`）输出 profile + `engine_support`；`service-plan` / `/v1/oryn/configuration` 在引擎不提供时给 `engine_does_not_provide_qwen4_support_use_vllm_qwen4_image` 警告 | 代码 |
| profile 查询口径 | 权重未下载时按 `repository.repo_id` 查已声明目标（当前注册 `Qwen/Qwen4-35B-A3B`）；FP8 变体 `Qwen/Qwen4-35B-A3B-FP8` 未单独注册，下载后从 checkpoint `config.json`（`model_type=qwen4_moe`）解析即可。`oryn profile` 在两者都不满足时报 `pending_model_configuration` | 代码 + 冒烟（2026-12-05） |

结论：**只有 vLLM main / 官方 qwen4 镜像能加载此 checkpoint；已发布版不行。** 权重缺失或引擎不匹配时，Oryn 的自动 MTP/parser 只会给出明确的 disabled/fallback 原因，不会假装可用。

## 4. Oryn 默认挂载项（声明默认值，非验收结论）

默认值集中声明在 `budian/model_profile.py:371-398`（`_QWEN4_ENGINE` / `QWEN4_35B_A3B`），由 `budian/runtime.py:129 command()` 与 `budian/speculation.py`、`budian/protocol.py` 消费。用户在配置/CLI 显式给出的值优先。

| 挂载项 | 默认 | 代码位置 | 说明 |
|---|---|---|---|
| `--trust-remote-code` | 开 | `runtime.py:158-165`；配置 `trust_remote_code` | 官方 tokenizer 参考实现依赖；`false`/`--no-trust-remote-code` 可关 |
| `--max-model-len` | `auto_fit_context=true` 时传 **`-1`**（vLLM api_server 的自动 fit 约定；上游没有 `auto` 这个 argparse 值） | `runtime.py:140-147` | profile 的 `max_model_len_auto` 只记录 recipe 允许 auto-fit，并在 `context_plan.engine_auto_fit_allowed` 报告，不改变 argv；固定配置时传保存的 `max_model_len` |
| `--kv-cache-dtype` | 声明 `nvfp4`；**仅 SM100 家族自动采用**，其他架构自动回落 `fp8` 并告警；显式请求保留 + warning。Qwen4 上显式 `fp8_e5m2` 也回落 `fp8`（reason `qwen4_qsa_rejects_fp8_e5m2`） | `optimization.py:121 effective_kv_dtype()`；`runtime.py:111 target_kv_dtype()`；`runtime.py:146-152`；`config.py:78` | `nvfp4` KV 是 QAT 能力，需目标架构 `Qwen4MoeForConditionalGeneration`；sm120 不支持（见 §6） |
| `--attention-config.indexer_kv_dtype` | `fp8` | `runtime.py:174-176`；配置 `indexer_kv_dtype` | 以两个 argv 项（点号键 + 值）传给上游 recipe 形式 |
| `--disable-flashinfer-autotune` | Qwen4 配置 `disable_flashinfer_autotune` 默认 true | `runtime.py`；配置 `disable_flashinfer_autotune` | 上游注册 `--enable-flashinfer-autotune`；`FlexibleArgumentParser` 的 `EnableDisableAction` 派生该 `--disable-` 别名（静态审计见 [升级差异](vllm-upgrade-diff.md) §6.4） |
| `VLLM_USE_RUST_FRONTEND=1` | 子进程环境 | `runtime.py:96-110`；配置 `vllm_rust_frontend`；`runtime.py:407` | 显式传入后端子进程，不修改父进程环境 |
| `--tool-call-parser qwen4` | 模板含 `<tool_call>`+`<function=`，或模板缺失时按 profile 默认 | `protocol.py:54`；配置 `tool_call_parser` | 不存在 `qwen4_coder`；不要用 `qwen3_coder` 伪装 |
| `--reasoning-parser qwen4` | 模板含 `<think`+`</think`，或模板缺失时按 profile 默认 | 同上；配置 `reasoning_parser` | Qwen4 标记是无 `>` 的 `<think`/`</think` |
| `--speculative-config` | 启用 MTP 且声明层数/权重组/引擎都通过时：`{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`；`mtp_draft_tokens`/`mtp_index_share` 非 null 时覆盖 | `speculation.py:169 plan()`；`config.py:99-100` | 3 与 `true` 来自官方 recipe；`num_speculative_tokens` 不是收益承诺 |
| adaptive verification | **族级默认关**，`adaptive_disabled=qsa_pending_verification`；即使 `mtp_adaptive_verification=true` 也不会给 Qwen4 打开 | `speculation.py:13-16/195-208` | QSA 只有 UNIFORM_BATCH CUDA graph，recipe 未启用；实机验证前不开启、也不报错拒绝 |
| `--language-model-only` | `vision_enabled=false` 且 profile 声明视觉时追加 | `runtime.py:180-185` | 跳过视觉塔省显存 |
| `--attention-backend` | **不传**（即使用户配置了也不进入 argv，config 计划里记 `attention_backend_ignored`） | `runtime.py:199-207`；`optimization.py:185-195` | QSA 在模型内部绑定 backend，命令行参数不生效 |
| `--moe-backend` | `auto`（不启用 MegaMoE） | `config.py` `moe_backend`；`optimization.py` | MegaMoE 仅 SM90/SM100 且必须显式 `deep_gemm_mega_moe`；`auto` 不会选它 |
| `--enable-prefix-caching` | 开（KV 保留开启时） | `runtime.py` | 上游 recipe base args 含此项 |

示例：

```bash
# 查看声明的 profile 与已安装引擎支持（不需要权重/GPU；权重未下载时用已注册的 repo_id 查）
oryn config set repository.repo_id Qwen/Qwen4-35B-A3B
oryn profile
# 用官方 FP8 变体启动（需要 vLLM main / qwen4 镜像已装在当前环境；下载后 profile 从本地 config.json 解析）
oryn serve Qwen/Qwen4-35B-A3B-FP8 --served-model-name budian --auto-fit-context
```

`--kv-cache-dtype nvfp4` 只在 SM100 家族自动采用；在 4090（sm89）/5090 与 RTX PRO 6000（sm120）上显式请求会保留并被告警（sm120 会被上游 QSA 直接拒绝，见 §6）。

## 5. 权重与显存（引用 [硬件矩阵](qwen4-hardware-matrix.md)）

**GPU 常驻权重 ≠ checkpoint 文件总量**：checkpoint 里 n-gram/PLE 表默认 offload 到 host RAM。

| 格式 | GPU 常驻权重 | host n-gram 表 | 来源 |
|---|---|---|---|
| BF16 | 72.7 GB = **67.71 GiB** | 41 GB | 官方 recipe；[硬件矩阵](qwen4-hardware-matrix.md) §1.1 |
| FP8 | 39.7 GB = **36.97 GiB** | 20.5 GB | 同上 |
| 4-bit（估算） | ≈18.2 GB = **16.95 GiB** | 未声明 | 无官方 checkpoint；在线 INT4 在 CUDA 上不可用，只能赌社区 W4A16/NVFP4，`pending_verification`（见 [量化路径](qwen4-quantization.md)） |

KV 只发生在 **10 个 full-attention 层**（30 层线性注意力是每序列固定状态）：

| KV dtype | 每 token | 1M 上下文 | 备注 |
|---|---|---|---|
| BF16 | **20,480 B**（20.0 KiB） | 20.0 GiB | 硬件矩阵 §1.2 |
| FP8 (e4m3) | **10,240 B** | 10.0 GiB | 同上 |
| NVFP4 | **5,760 B** | 5.625 GiB | 与 recipe "about 3.6×" 吻合；**sm120 不可用** |

另外每并发序列还有 GDN + PLE short_conv 状态（`MambaSpec`，与 KV 共用同一 KV 池）：约 **0.0601 GiB/序列**（无 MTP）、**0.0615 GiB/序列**（MTP=3）——见 [硬件矩阵](qwen4-hardware-matrix.md) §1.3 的逐项算式。Oryn `budian/hardware.py` 的 profile KV 估算只算 full-attention KV，线性状态作为 `linear_state` 单独报告。

按单卡、TP=1、运行时预留 2 GiB 的推算（硬件矩阵 §0）：

| 卡 | 官方 FP8 权重 | 必须的量化 | 1M 上下文 | 关键限制 |
|---|---|---|---|---|
| RTX 4080 32GB（sm89） | 装不下 | 4-bit（≈16.95 GiB，未验证） | fp8 KV 理论可到 1.13M（封顶 1M） | 无 MegaMoE；4-bit 加载 `pending` |
| RTX 4090 48GB（sm89） | **可以**（余 ~5.67 GiB） | 官方 FP8 | nvfp4 KV 下 ~1.06M→1M；bf16 KV 仅 ~0.30M | 改装卡规格待实机 |
| RTX 5090 32GB（sm120） | 装不下 | 4-bit（未验证） | fp8 KV 理论可到 1M | **nvfp4 KV 直接 NotImplementedError**；无 MegaMoE |
| RTX PRO 6000 Blackwell Max-Q 96GB（sm120） | 可以（余 ~50 GiB） | 无需量化 | fp8 KV 下 1M 稳定；BF16 KV 差 ~0.36 GiB | **nvfp4 KV 不可用**；96GB 规格待实机 |

上游门禁（详见 [硬件矩阵](qwen4-hardware-matrix.md) §3）：非 BF16 模型 dtype 直接抛错；`fp8_e5m2` KV 会被上游 QSA 拒绝（Oryn 对 Qwen4 目标改为回落 `fp8` 并记 policy，而不是让启动失败）；sm120 上 `nvfp4` KV 直接抛错；`head_dim != 256` 的 nvfp4 KV；KV 量化插件；DCP/PCP>1；PLE/QSA 的 DBO/ubatch；PP>1 + PLE；sm89/sm120 上 `deep_gemm_mega_moe`。

## 6. Oryn 自身限制（当前实现）

- `CONTEXT_LIMIT = 264 * 1024`（`budian/config.py:10`）：`max_model_len` 校验仍封顶 270,336 token。Qwen4 原生 1M 只能通过 `auto_fit_context=true`（argv `--max-model-len -1`）交给引擎按显存决定；**要把 1M 作为固定配置，需要单独决定是否放开该上限**（`pending`）。
- `recommend`（`budian/hardware.py:139`）对声明了 profile 的模型用 `kv_geometry()` 与 `linear_state_estimate()`；对未识别模型保持旧的保守行为（混合注意力不给 KV 估算）。所有结果都是 `estimate_only`。
- `--attention-backend` 对 Qwen4 被忽略（不进入 argv），`--moe-backend` 仍按用户显式值透传——在 sm89/sm120 上显式选 `deep_gemm_mega_moe` 会启动失败（上游门禁）。
- 视觉入口只支持内联 base64 图片；**Qwen4 的视频输入（`video_url` + `fps`）在 Oryn 网关没有对应支持**，模型能力存在但网关未接。

## 7. 验收矩阵草案

| 层 | 现在可做（CPU/源码级） | 必须 GPU | 待实测项 |
|---|---|---|---|
| 模型/引擎事实 | `model_profile.resolve`/`describe`、`engine_support` 对新旧快照的判定、config/layer_types 校验 | — | 真实 checkpoint `config.json` 与内置常量是否逐字段一致 |
| 启动参数 | `oryn profile`、`service-plan`、合成 config 下的 argv 断言（`tests/test_qwen4_serve.py`） | 在 qwen4 镜像内真实接受这些 flag | `--max-model-len -1` 的实际 fit 行为/下调幅度、`--language-model-only` 与视觉请求 |
| MTP | `oryn mtp-plan` 的 family/层数/权重前缀/引擎探测、`speculative_config` 内容 | 1 层 MTP 真实 draft/verify 与接受率 | 收益/成本、是否额外占 KV、是否可开 adaptive |
| 协议 | 模板标记 → `qwen4` parser 选择、显式覆盖、模板缺失时 profile 默认 | 真实返回的工具调用/思考块解析 | 流式边界、`reasoning_effort` 语义 |
| KV/显存 | 声明字段算术（20,480/10,240/5,760 B/token、线性状态、权重 baseline） | 实际 KV 池大小、峰值显存 | 4090 48GB 与 PRO 6000 96GB 的真实可用长度 |
| 质量/性能 | — | GSM8K/AIME 类比、长上下文 needle、视觉 | TTFT/TPOT/吞吐/稳定性；**不得写"已验收/已提速"** |

## 8. pending_verification 清单

1. 四张目标卡的真实启动/forward 与显存峰值（本机无 GPU）。
2. Qwen4 + `nvfp4` KV 的实机可用性：Ada（sm89）代码门禁允许但未验证；sm120 明确拒绝。
3. 4-bit（社区 W4A16/NVFP4）checkpoint 在 vLLM main 的加载与正确性；官方只发 BF16/FP8。`zerobudian` 的 NVFP4 W4A4 与 INT4 W4A16 转换已发布元数据，但权重上传、PLE 命名/格式兼容与真机验收仍 `pending`（见 [量化路径](qwen4-quantization.md) §7.1）。
4. `deep_gemm_mega_moe` vs 默认 FusedMoE 的实测差异；sm120 上 `b12x`/`flashinfer_b12x` 与 Qwen4 的组合。
5. MTP 1 层实际收益、是否额外占用 KV、adaptive verification 能否开启。
6. N-gram/PLE host 表在 Oryn 部署形态下的 host RAM 预算与启动时间。
7. `auto_fit_context`（argv `--max-model-len -1`）的实际上限与下调幅度、是否放开 Oryn 264K 硬上限。
8. 视频输入在网关层的支持（当前只有图片）。

## 9. 来源

- 模型/权重/模板：[docs/qwen4-model-facts.md](qwen4-model-facts.md)（HF API、config.json、README、tokenizer-compat 模板、ModelScope 镜像、vLLM recipe）。
- vLLM 支持与门禁：[docs/qwen4-vllm-support.md](qwen4-vllm-support.md)（main `a12e661` 源码核对 + §11 本地 `1c6a23c` 快照实测更正）。
- 硬件与显存算式：[docs/qwen4-hardware-matrix.md](qwen4-hardware-matrix.md)（源码级推算，未上机）。
- 上游 recipe：<https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>；镜像 `vllm/vllm-openai:qwen4`。
- 模型仓库：<https://huggingface.co/Qwen/Qwen4-35B-A3B>、<https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8>、<https://modelscope.cn/models/Qwen/Qwen4-35B-A3B>。
- 锁定快照：`docs/upstream-lock.json`（`1c6a23c270ec8278efe23a0bdec04487c4718e5a`）。
- 量化路径：[Qwen4 量化路径取证](qwen4-quantization.md)（FP8/FP4/INT4、MoE/PLE、在线量化、社区 4-bit 权重；同为源码级推算）；与 [vLLM 取证](qwen4-vllm-support.md) §5 的结论一致。

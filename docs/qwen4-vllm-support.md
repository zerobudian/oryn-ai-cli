# Qwen4-35B-A3B / `qwen4_moe` 在 vLLM 中的支持现状（取证）

状态：**取证完成**（2026-12-05）。本文只写已核实的上游事实；无法核实的一律标 `pending_verification` 并列出查过的来源。

结论先行：

1. vLLM **main 分支已支持** Qwen4-35B-A3B：`Qwen4MoeForConditionalGeneration` 已注册，`model_type=qwen4_moe` 有专门 config 适配层，内置 MTP、`qwen4` tool/reasoning parser 和官方 recipe。但该支持**尚未进入任何已发布版本**（`v0.34.0`、`v0.35.0rc1` 都没有）。
2. Oryn 当前锁定的 vLLM 快照 `ecd1e125`（2026-10-23）**无法加载该模型**：没有 `qwen4_moe` config 适配、没有 `Qwen4Moe*` 注册、没有 `qwen4` parser、没有 recipe。
3. 官方 recipe 要求**专用 Docker 镜像**（`vllm/vllm-openai:qwen4`），`pip: false`；从 PyPI 装已发布 vLLM 不可行。
4. 该模型是"混合线性注意力 + Qwen Sparse Attention（QSA）+ 256 专家 MoE + PLE n-gram 表 + 视觉塔"的组合，硬件门槛高（FP8 权重 39.7 GB + 20.5 GB host n-gram 表，建议 ≥48 GB 显存；BF16 为 72.7 GB + 41 GB）。

---

## 0. 版本矩阵（证据）

| 上游状态 | 日期 | 模型注册 | `qwen4` 解析器 | Qwen4 recipe | 能否加载 Qwen4-35B-A3B |
| --- | --- | --- | --- | --- | --- |
| Oryn 锁定 commit `ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77` | 2026-10-23 | 只有 `Qwen4Exp*`（实验架构，用于 Qwen3.8-Flash-Next） | 无 | 无 | **否** |
| tag `v0.34.0` | 已发布 | — | — | `recipes/models/Qwen/` 目录中没有 `Qwen4-35B-A3B.yaml` | **否**（recipe 列表证据） |
| tag `v0.35.0rc1`（查询时最新 tag） | — | — | `vllm/parser/qwen4.py` 返回 404 | 同名 recipe 路径返回 404 | **否**（404 证据） |
| main `a12e661afbf633b804cdc81f69f11801eed71c94` | 2026-12-05T08:32:45Z | 有 `Qwen4MoeForConditionalGeneration` | 有 | 有（`date_added: 2026-12-04`） | **是** |

引入 Qwen4 MoE 的关键 commit：**`937ab3837e9b19af5e79681c800e3c2edd3920e5` — "[Model] Add Qwen4 MoE (#71659)"，2026-12-04T17:23:14Z**。
（随后 main 上还有 `f10d8e4` "[Bugfix][Qwen4Exp] Pass quant_config to the MTP lm_head" 等若干修复，2026-12-05T02:46Z。）

Oryn 快照日期来源：GitHub commit API `https://api.github.com/repos/vllm-project/vllm/commits/ecd1e125...`（commit date = 2026-10-23T15:33:03Z）。
main HEAD 与 tag 列表来源：`git ls-remote https://github.com/vllm-project/vllm`（HEAD = `a12e661`，2026-12-05T08:32Z 提交）与 `git ls-remote --tags`（最新 tag 为 `v0.35.0rc1`）。
tag 内是否含该模型：GitHub contents API
`https://api.github.com/repos/vllm-project/vllm/contents/recipes/models/Qwen?ref=v0.34.0`（列表无 Qwen4）、
`https://api.github.com/repos/vllm-project/vllm/contents/recipes/models/Qwen/Qwen4-35B-A3B.yaml?ref=v0.35.0rc1`（404）、
`https://api.github.com/repos/vllm-project/vllm/contents/vllm/parser/qwen4.py?ref=v0.35.0rc1`（404）。

本文所有 `file:line` 行号均指 **main `a12e661` 的快照**（本地 clone 核对）；上游仍在高速变动（该支持合入不到 24 小时），行号可能位移。

---

## 1. 模型注册表与实现文件

### 1.1 注册表（`vllm/model_executor/models/registry.py`，main `a12e661`）

| 架构字符串 | 模型实现模块 | 类 | 行号 |
| --- | --- | --- | --- |
| `Qwen4MoeForConditionalGeneration`（HF config 实际使用的 architecture） | `vllm.models.qwen4_exp` | `Qwen4ExpForConditionalGeneration` | 648–655 |
| `Qwen4ExpForConditionalGeneration`（同实现，别名） | `vllm.models.qwen4_exp` | `Qwen4ExpForConditionalGeneration` | 648–651 |
| `Qwen4ExpForCausalLM`（纯文本加载路径） | `vllm.models.qwen4_exp` | `Qwen4ExpForCausalLM` | 116–119 |
| `Qwen4ExpMTP`（MTP drafter） | `vllm.models.qwen4_exp` | `Qwen4ExpMTP` | 787 |

要点：**vLLM 里没有 `qwen4_moe.py`／`Qwen4MoeForCausalLM` 这样的文件或类**。官方架构名 `Qwen4MoeForConditionalGeneration` 只是 `Qwen4Exp*` 实现的别名；实现目录为 `vllm/models/qwen4_exp/`（`common/`、`nvidia/`、`amd/` 三套子目录）。

- 模型类：`vllm/models/qwen4_exp/nvidia/model.py` → `Qwen4ExpForCausalLM`（L806）、`Qwen4ExpForConditionalGeneration`（L1063）。
- MTP 实现：`vllm/models/qwen4_exp/nvidia/mtp.py` → `Qwen4ExpMultiTokenPredictor`（L180）、`Qwen4ExpMTP`（L436）。
- QSA 注意力：`vllm/models/qwen4_exp/nvidia/qsa.py` → `Qwen4ExpQSAAttention`、`Qwen4ExpQSABackend`、`Qwen4ExpQSAHiSparseBackend`。
- 平台守卫：`vllm/models/qwen4_exp/__init__.py` 对 XPU/TPU 直接 `raise NotImplementedError("Qwen4Exp currently supports CUDA and ROCm only")`；AMD 实现在 `vllm/models/qwen4_exp/amd/`。

### 1.2 `model_type=qwen4_moe` 的 config 适配

`vllm/transformers_utils/config.py` L447–458：

```python
elif model_type == "qwen4_moe":
    from transformers import Qwen4ExpConfig
    # Temporary adapter until Transformers supports qwen4_moe configs.
    for section in ("text", "vision"):
        if f"{section}_config" in config_dict:
            config_dict[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
    config_dict["model_type"] = "qwen4_exp"
    ...
    config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)
```

即：vLLM 在加载时把 `qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_vision` 改写成 Transformers 的 `qwen4_exp*` 配置再交给模型实现。**依赖 Transformers 提供 `Qwen4ExpConfig`**：main 的 `requirements/common.txt` 要求 `transformers >= 5.16.1, < 5.26.0`（HF 模型卡 `transformers_version` 为 `5.26.0.dev0`，仅说明其导出环境）。

单测证据：`tests/models/qwen4_exp/test_config.py::test_qwen4_moe_checkpoint_config_loads` 明确断言 `qwen4_moe` + `Qwen4MoeForConditionalGeneration` + 嵌套 `qwen4_moe_text`/`qwen4_moe_vision` 能加载为 `qwen4_exp` 并解析到 MoE 架构。

### 1.3 模型级 config hook 与约束

- 映射：`vllm/model_executor/models/config.py` L2062 `"Qwen4MoeForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig`。
- 约束（`Qwen4ExpForConditionalGenerationConfig.verify_and_update_config`，同文件 L1622 起）：
  - `hc_count > 1`（gated residual 流数，Qwen4 为 4）；
  - MoE sequence parallel 时 `PP=1`；
  - 有 PLE 或 QSA 时 **不支持 dual-batch overlap / microbatch**（`enable_dbo`、`ubatch_size>1` 会 `NotImplementedError`）；
  - PLE 的 n-gram 表需要 PP=1（非首 rank 拿不到 raw input_ids）；
  - speculative method 只允许 `mtp` / `ngram` / `ngram_gpu`。

---

## 2. MTP（Multi-Token Prediction）

### 2.1 HF config 字段（`Qwen/Qwen4-35B-A3B` 的 `config.json`）

```json
"mtp_num_hidden_layers": 1,
"mtp_use_dedicated_embeddings": false,
"mtp": {"hybrid": true, "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": null,
        "num_hidden_layers": 1, "rope_theta": 10000000},
"hc_count": 4
```

（来源：`https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json`；FP8 版本同字段。）

### 2.2 vLLM 侧实现与注册

- drafter 注册：`Qwen4ExpMTP`（registry L787）。
- speculative 归一化：`vllm/config/speculative.py` L1069–1090：
  - `model_type in {"qwen4_exp", "qwen4_exp_text"}` → `qwen4_exp_mtp`；
  - `n_predict` 来自 `text_config.mtp_num_hidden_layers`（回退 `num_nextn_predict_layers`）；
  - `hc_mult = int(text_config.hc_count)`；
  - `index_share_for_mtp_iteration` 取自 `text_config.index_share_for_mtp_iteration`（可由 `--speculative-config` 覆盖，见 `MTPSpeculatorConfig.apply_options`）；
  - 架构改写为 `["Qwen4ExpMTP"]`。
- `MTPModelTypes` 包含 `qwen4_exp_mtp`（同文件 L90），`method="mtp"`（L96）。
- `MTPSpeculatorConfig.supported_options` 包含 `index_share_for_mtp_iteration`（`vllm/v1/worker/gpu/spec_decode/mtp/config.py`）。

### 2.3 官方 recipe 的推荐配置

`recipes/models/Qwen/Qwen4-35B-A3B.yaml`（main `a12e661`）：

```text
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

AMD 变体额外加 `"draft_lm_head_quantization":"fp8"`；Zhenwu PPU 变体用 `{"method":"mtp","num_speculative_tokens":3}`。
注意：`use_multi_module_mtp()` 在 `index_share_for_mtp_iteration=true` 时返回 False（`vllm/config/speculative.py` L2103–2120 附近），即官方配置走**单 MTP 模块多步 draft**，不是 MultiModuleMTP。

### 2.4 adaptive verification 是否适用

已核实的通用约束（`docs/features/speculative_decoding/adaptive_verification.md`）：

- 支持"model-based drafters（EAGLE、MTP、DFlash、DSpark 等）"；开关为 speculative config 里的 `enable_adaptive_verification`（默认关）；
- 要求 full CUDA graphs（`--enforce-eager` 会被拒绝）；
- 不支持 LoRA、pipeline parallelism；无 confidence head 时不能同时开 `use_local_argmax_reduction`；
- 注意力后端必须能容忍"设备端决定的 query 长度"。

Qwen4 特有证据：

- QSA 的 metadata builder 声明 `_cudagraph_support = AttentionCGSupport.UNIFORM_BATCH`（`vllm/models/qwen4_exp/nvidia/qsa.py` L194），并且**没有覆盖** `get_varlen_cudagraph_max_query_len()`（全文件无该定义；基类默认返回 `None`，含义是"不能 replay 变长 decode batch"，见 `vllm/v1/attention/backend.py` L661–684）。
- 同时 `qsa.py` L282 有一句注释 `# Exact under adaptive verification, which trims drafts only on device.`，说明上游对该组合有考虑。
- 官方 Qwen4 recipe **未启用** adaptive verification。

结论：**MTP 本体在 vLLM 文档层面的 adaptive verification 支持范围内，但 Qwen4/QSA 组合是否可开启 = `pending_verification`**（需要实机启动验证；不满足"变长 decode cudagraph"则会在启动或首步失败）。建议 Oryn 对 `qwen4_moe` 默认关闭 adaptive verification（即 `mtp_adaptive_verification=False` 的族级覆盖），除非实机验证通过。

---

## 3. 混合注意力（30 层 `linear_attention` + 10 层 `full_attention`）

HF config：40 层 `layer_types` 中每 4 层为 `linear_attention, linear_attention, linear_attention, full_attention`（`full_attention_interval: 4`）。
模型卡原文：`40 layers = 10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`（`https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/README.md`）。

### 3.1 线性注意力层（Gated DeltaNet）

- 实现：`QwenGatedDeltaNetAttention`（`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`），在 `vllm/models/qwen4_exp/nvidia/model.py` L306 起创建。
- 后端：`--mamba-backend`，取值 `triton` / `flashinfer` / `cpu`（`vllm/config/mamba.py` L26–34），**默认 `triton`**（`vllm/engine/arg_utils.py` L827）；对应 `MambaConfig.backend`。
- 前缀缓存/ReplaySSM：文档明确 "Qwen3.5 and Qwen4Exp models (Gated DeltaNet hybrids) support ReplaySSM for standard decoding with `--mamba-backend triton`, with or without prefix caching"，并注明 **GDN ReplaySSM 不支持 speculative decoding**、不支持 `--enable-mamba-cache-stochastic-rounding`、`--replayssm-buffer-len` 不得超过 32（`docs/features/automatic_prefix_caching.md` L81–95）。ReplaySSM 是 opt-in（`--use-replayssm`），官方 Qwen4 recipe 未启用。
- chunked prefill：vLLM 默认开启（`vllm/config/scheduler.py` L165 `enable_chunked_prefill: bool = True`），Qwen4 的 QSA 走 paged sparse prefill 路径（`qsa_sparse_paged_prefill`，`qsa.py` L75 导入、L600+ 调用），recipe 未禁用 chunked prefill → **混合注意力 + chunked prefill 是官方默认组合**。

### 3.2 Qwen Sparse Attention 层（QSA，full_attention）

- 实现：`Qwen4ExpQSAAttention`（`vllm/models/qwen4_exp/nvidia/qsa.py` L706 起），继承 `Qwen3NextAttention, AttentionLayerBase`；backend 类 `Qwen4ExpQSABackend`（L367），`get_name()` 返回 **`"QWEN4_EXP_QSA_TRITON"`**（L386）。
- 注意力后端**不由 `--attention-backend` 选择**：QSA 是模型自带的注意力 owner，在 `__init__` 里直接绑定 `self.attn_backend = Qwen4ExpQSAHiSparseBackend if index_group else Qwen4ExpQSABackend`（`qsa.py` L866–868，`get_attn_backend()` L961 返回它）；标准 FA/FlashInfer 后端表不适用于这 10 层。FlashInfer 只在 **SM100 family** 上参与 QSA prefill（`ops/qsa_flashinfer.py` L20–39：`is_device_capability_family(100)` + `has_flashinfer()` + 几何约束），其余走 Triton 稀疏 kernel。
- KV cache 支持（`qsa.py` L374–381、L728–753）：
  - 模型 dtype 必须是 **BF16**（`if model_config.dtype != torch.bfloat16: raise NotImplementedError("Qwen4Exp QSA currently requires BF16")`）；
  - 必须 paged KV cache；
  - KV dtype 白名单：`auto` / `bfloat16` / `fp8` / `fp8_e4m3` / `nvfp4`；**不支持 `fp8_e5m2`**；
  - `nvfp4` KV 只允许目标架构为 `Qwen4MoeForConditionalGeneration`（MTP drafter 时看 target），否则 `NotImplementedError("QSA QAT NVFP4 KV cache requires Qwen4MoeForConditionalGeneration")`；
  - `quant_config.kv_cache_scheme is not None` 会直接 `NotImplementedError("Qwen4Exp QSA does not support KV quantization")`（L753；KV 走 `--kv-cache-dtype`，不走量化插件）；
  - 不支持 context parallelism（PCP/DCP>1 会报错）；`supports_dcp = False`；
  - `supports_kv_connector()` 返回 False（普通 KV connector 不可用；HiSparse 走单独的 `Qwen4ExpQSAHiSparseBackend` 与 `HiSparseConnector`，见 `docs/design/hisparse.md` L53 起）；
  - 要求 causal decoder attention。
- CUDA graph：QSA metadata builder 声明 `AttentionCGSupport.UNIFORM_BATCH`，`supports_update_block_table=True`、`supports_draft_decode_metadata_update=True`，并配合 `eager_break_during_capture`（`vllm/compilation/breakable_cudagraph`）在 capture 期间做 eager break；因此**支持 CUDA graph，但只覆盖 uniform（等长）decode batch**，变长 decode（adaptive verification 等）不在 UNIFORM_BATCH 覆盖范围内。
- 显存/长上下文：indexer budget = 2048 tokens（或 512 个压缩 block），`indexer_compress_ratio=4`，QSA 只读稀疏选中的 block。

### 3.3 对部署参数的含义

- 不要给 Qwen4 传 `--attention-backend`（QSA 硬绑定；传了也不会作用到 QSA 层，且可能与"硬编码 backend"类校验冲突）。
- 不要给 Qwen4 开 `--enable-dbo` / `--ubatch-size>1`（模型 config hook 直接拒绝）。
- 不要给 Qwen4 开 `--decode-context-parallel-size` / `--prefill-context-parallel-size`（QSA 不支持）。
- `--kv-cache-dtype nvfp4` 仅在目标架构是 `Qwen4MoeForConditionalGeneration` 时可用；SM121（DGX Spark）不支持，recipe 该机型改用 `--kv-cache-dtype fp8`。
- indexer 自己的 cache dtype 由 `--attention-config '{"indexer_kv_dtype":"fp8"}'` 控制（`vllm/config/attention.py` L108；recipe 在 hopper/blackwell 覆盖里设置）。

---

## 4. MoE（256 专家、top-8 + 1 shared）

HF config：`num_experts=256`、`num_experts_per_tok=8`、`moe_intermediate_size=512`、`shared_expert_intermediate_size=512`；模型卡：`8 Routed + 1 Shared`。

### 4.1 实现路径

- 默认：`Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock)`（`vllm/models/qwen4_exp/nvidia/model.py` L181 起）→ 走 vLLM 通用 `FusedMoE` / `RoutedExperts` 路径，按 checkpoint 量化格式与平台选择 kernel。
- 可选：`Qwen4ExpMegaMoeBlock`（`vllm/models/qwen4_exp/nvidia/mega_moe.py`，DeepGEMM MegaMoE，支持 routed experts 为 MXFP8 / MXFP4 / NVFP4 / BF16 存储）。触发条件是**显式** `--moe-backend deep_gemm_mega_moe`：
  `model.py` L342 `if vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS`，而 `NATIVE_MEGA_MOE_BACKENDS = frozenset({"deep_gemm_mega_moe"})`（`vllm/config/kernel.py` L192）。
  **`moe_backend="auto"` 不会自动切到 MegaMoE**（Qwen4 的写法只认字面量）。官方 recipe 在 NVIDIA 上不传 `--moe-backend`，即默认走通用 FusedMoE。
- EPLB：`Qwen4ExpMixtureOfExperts`（`model.py` L444 起）实现 vLLM EPLB 协议（`set_moe_parameters` / `update_physical_experts_metadata`），routed experts 可被 EPLB 重排。

### 4.2 `moe_backend` 取值（`vllm/config/kernel.py` L128–156，main `a12e661`）

`auto, triton, batched_triton, deep_gemm, deep_gemm_mega_moe, cutlass, flashinfer_trtllm, flashinfer_cutlass, flashinfer_cutedsl, flashinfer_moe_ep_cutedsl, flashinfer_b12x, b12x, flashinfer_moe_ep_mega_deep_gemm, marlin, humming, triton_unfused, aiter, aiter_mega_moe, aiter_triton_mxfp4_bf16, aiter_triton_mxfp4_mxfp4, aiter_flydsl_mxfp4_bf16, aiter_triton_mxfp8_mxfp8, flydsl, hpc, emulation, rdna3, rdna3_int4_int8`。

`--moe-backend` 由 `vllm/engine/arg_utils.py` 暴露（Oryn 侧对应 `budian/runtime.py` L90 已支持该 flag 透传）。

### 4.3 专家并行相关 flag 是否存在

| flag | 是否存在 | 证据 |
| --- | --- | --- |
| `--enable-expert-parallel` | 存在 | `vllm/config/parallel.py` L308 `enable_expert_parallel: bool = False`；arg_utils 注册；官方 recipe 在 Zhenwu 810E 变体使用 |
| `--enable-eplb` | 存在 | `vllm/config/parallel.py` L325 `enable_eplb: bool = False` |
| `--moe-tensor-parallel-size` | **不存在**（main 全仓 grep 无此参数） | `vllm/config/` 下无该字段，arg_utils 无该 flag |
| `--use-sequence-parallel-moe`（`parallel_config.use_sequence_parallel_moe`） | 存在 | `vllm/config/parallel.py` L988 属性、L1013 使用；Qwen4 要求此时 PP=1（models/config.py L1639–1644） |

MoE 的张量并行仍用 `--tensor-parallel-size`；专家并行用 `--enable-expert-parallel`；不要试图传 `--moe-tensor-parallel-size`。

### 4.4 256 experts / top-8 的 kernel 推荐（按平台，附证据）

- **Blackwell（SM100/B200/B300/GB200/GB300）**：
  - 默认（官方 recipe）：FP8 block 量化 checkpoint + 通用 FusedMoE，`moe_backend=auto`；未在 recipe 中指定 MoE kernel。
  - 想要 NVFP4/MXFP4 MoE：`--moe-backend deep_gemm_mega_moe`（kernel.py docstring：SM100 上支持 MXFP4、MXFP8、NVFP4 或 BF16 experts；单测 `tests/models/qwen4_exp/test_mega_moe.py` 覆盖 `mega_moe_expert_formats`）；
  - 或 `--moe-backend flashinfer_moe_ep_cutedsl`（kernel.py：Blackwell SM100/SM103 上 NVFP4/MXFP4，**要求 expert parallelism + NVSHMEM**）。
- **Hopper（SM90/H100/H200）**：`deep_gemm_mega_moe` 支持 "MXFP4 or 128x128 block-FP8 on SM90"（kernel.py docstring）→ 与官方 FP8 checkpoint 的 128×128 block 尺度匹配；但仍非 recipe 默认。
- **Ada（SM89，L40S / RTX 6000 Ada）**：`pending_verification`。官方 recipe 的 `hardware` 列表里没有 Ada（FP8 变体 `supported_hardware` 为 h100/h200/b200/gb200/b300/gb300/rtx_pro_6000/dgx_spark_gb10/mi350x/mi355x/m890），vLLM 也没有为 Qwen4 MoE 文档化 SM89 的专用 kernel。理论上可走的 INT4 weight-only 路径是 `marlin` + `int_wna16` oracle（`vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` → `marlin_moe`），但没有任何 Qwen4 + Ada + INT4 的实测证据，不要当成已验证能力。
- **AMD（MI350X/MI355X/M890/810E）**：recipe 用 `--quantization mxfp4` / `--quantization-config '{"moe":"mxfp4"}'` 在线把 routed experts 量化成 MXFP4；810E 用 `--enable-expert-parallel`（TP2）。M890/810E 使用第三方镜像（recipe 的 `hardware_overrides`，`vllm_version: "0.34.0"`，非官方 tag）。

---

## 5. 量化（FP4 / NVFP4 / INT4）

### 5.1 官方 checkpoint

| repo | 格式 | 证据 |
| --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | BF16（72.7 GB 权重 + 41 GB host n-gram 表） | recipe `variants.bf16.vram_minimum_gb: 88` + 描述 |
| `Qwen/Qwen4-35B-A3B-FP8` | FP8（`quant_method: "fp8"`，`weight_block_size: [128,128]`，`activation_scheme: "dynamic"`；39.7 GB + 20.5 GB host 表） | `https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/raw/main/config.json`；recipe `variants.default` |

注意 FP8 checkpoint 的 `modules_to_not_convert` 极长（lm_head、所有 `hyper_connection`、`linear_attn.*`、`mlp.gate`、shared expert、indexer `index_qk_proj`、视觉塔等），另有 `modules_to_convert: ["ple.ple_embedding.ngram_embedding"]`（在线量化）。这不是 compressed-tensors 的通用 W8A8 描述，按 `fp8` 方法加载。

### 5.2 NVFP4 KV cache（QAT）

- `--kv-cache-dtype nvfp4` 是 Qwen4 的原生卖点（约比 BF16 KV 小 3.6 倍），但**仅当目标架构为 `Qwen4MoeForConditionalGeneration`** 时允许（`qsa.py` L730–748）；SM121 不支持（recipe 对 `dgx_spark_gb10` 覆盖为 `--kv-cache-dtype fp8`）。
- indexer cache 另由 `--attention-config.indexer_kv_dtype fp8` 控制（recipe hopper/blackwell 覆盖）。
- 该能力来自 QAT，不是通用 NVFP4 attention 支持。

### 5.3 NVFP4 / MXFP4 权重

- 在线 requant：`--quantization mxfp4` + `--quantization-config '{"moe":"mxfp4"}'`（AMD recipe）；这是 **MoE experts 的 MXFP4**，不是整模型 NVFP4。
- ModelOpt FP4 检查点：Qwen4 实现里有专门处理 `modelopt_fp4` 的权重重映射（`vllm/models/qwen4_exp/nvidia/model.py` L107–116 `without_modelopt_fp4`，以及 `_remap_qsa_cache_scale_name` L116+），说明上游已考虑 ModelOpt FP4 导出；main 的 `vllm/v1/worker/gpu/spec_decode/mtp` 等模块对 `draft_lm_head_quantization` 也有支持。
- 社区已有 NVFP4 checkpoint：`RadixArk/Qwen4-35B-A3B-NVFP4`（ModelOpt，tags 含 nvfp4/modelopt）、`local-inference-lab/Qwen4-35B-A3B-NVFP4`（tags nvfp4/mxfp8/fp8）、`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`（tags sglang/modelopt/gptq）。**但 vLLM 官方 recipe 未列 NVFP4 权重变体，是否可直接加载 = `pending_verification`**（需实机跑 `--quantization modelopt_fp4` 或自动识别）。
- 社区还有 `kaushikvira/Qwen4-35B-A3B-nvfp4-basalt`、`Shockem/...-NVFP4-Basalt`，但 library 标注 `basalt`，不是 vLLM 生态格式，不纳入支持判断。
（以上列表来自 `https://huggingface.co/api/models?search=Qwen4-35B-A3B&limit=50`，2026-12-05 查询。）

### 5.4 INT4（AWQ / GPTQ）

- **官方没有任何 Qwen4 AWQ/GPTQ checkpoint**；vLLM 侧也没有针对 `qwen4_moe` 的 AWQ/GPTQ 文档或 recipe。
- HF 搜索到的唯一 INT4 类 Qwen4 权重是 `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`（tags：`int4`、`w4a16`、`compressed-tensors`、`vllm`、`rtx-3090`），以及 `StillDeadcode/qwen4-35b-a3b-iq8r-rtn`（Radiance/ROCm/RDNA4，非 vLLM 格式）。前者是否真的能在 vLLM main 上加载运行 = `pending_verification`。
- 通用机制上，vLLM 的 INT4 weight-only MoE 走 `int_wna16` oracle + `marlin_moe`（`vllm/model_executor/layers/fused_moe/oracle/int_wna16.py`），`moe_backend` 也接受 `"marlin"`；但 Qwen4 的注意力/PLE/HC 模块是否与该组合兼容没有证据。
- 结论：**Qwen4-35B-A3B 的 INT4（AWQ/GPTQ）原生 loader 支持 = `pending_verification`；调用方不应把"vLLM 支持 AWQ/GPTQ"外推成"支持 qwen4_moe 的 AWQ/GPTQ"。**

---

## 6. 工具调用 / 推理解析器

- 解析器名：**`--tool-call-parser qwen4`**、**`--reasoning-parser qwen4`**（没有 `qwen4_coder`；Qwen3-Coder 用的是 `qwen3_xml`，Qwen3 用的是 `qwen3`）。
  注册表：`vllm/tool_parsers/__init__.py` L225 `"qwen4": ("qwen4_engine_tool_parser", ...)`；`vllm/reasoning/__init__.py` L176 `"qwen4": ("qwen4_engine_reasoning_parser", ...)`。
  实现：`vllm/tool_parsers/qwen4_engine_tool_parser.py`（`Qwen4EngineToolParser`，`structural_tag_model = "qwen_3_coder"`）、`vllm/reasoning/qwen4_engine_reasoning_parser.py`、共享语法在 `vllm/parser/qwen4.py`（"Qwen3 grammar with Qwen4's protocol rules"，通过 `<tool_call>` 控制 token 才开 tool call，并在 content 状态删除 Qwen3 的裸 `<function=` fallback）。
- 官方文档：`docs/features/tool_calling.md` L534–543——支持模型 `Qwen/Qwen4-35B-A3B`、`Qwen/Qwen4-35B-A3B-FP8`；"Qwen4 uses the Qwen3-Coder XML format"；flags 就是 `--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`。
- 结构化输出：`docs/features/reasoning_outputs.md` L32 表 —— Qwen4-35B-A3B / `qwen4` / `json`, `regex` / ✅。
- thinking 控制（HF 模型卡）：`reasoning_effort` 取 `xhigh` / `high`（默认）/ `low` / `off`；`preserve_thinking` 默认开；`enable_thinking=False` 等价于 `reasoning_effort="off"`。采样：thinking 用 `temperature=1.0, top_p=0.95, top_k=20`；非 thinking 用 `0.7/0.80/20 + presence_penalty=1.5`。
- tokenizer/chat template：模型卡要求 **`trust_remote_code=True`** 并使用随仓库发布的参考 Tokenizer 实现（依赖 `tiktoken`）；只为兼容而提供 `tokenizer-compat/` 下的 Jinja 模板（token 级 ID 可能不同）。recipe 的 `base_args` 含 `--trust-remote-code`。

---

## 7. indexer / mRoPE / 1M 上下文 / 视觉编码器

| 能力 | Qwen4 的字段/实现 | vLLM 依赖点 |
| --- | --- | --- |
| 稀疏注意力 indexer | `indexer_budget: 2048`、`indexer_compress_ratio: 4`、`indexer_head_dim: 128`、`indexer_kv_heads: 1`、`indexer_n_heads: 4`（HF config）；模型卡："Indexer Structure: MQA with 4 Query Heads and 1 Shared Key Head; Budget: 512 blocks or 2048 tokens" | QSA 的 indexer 分支（`vllm/models/qwen4_exp/nvidia/qsa.py`、`ops/qsa_indexer.py`）；`common/qsa_indexer.py`；indexer cache dtype 由 `--attention-config.indexer_kv_dtype`（fp8/bf16/auto）控制；HiSparse 可把主 KV offload 到 host（`HiSparseConnector`，docs/design/hisparse.md） |
| mRoPE | `rope_parameters: {mrope_interleaved: true, mrope_section: [11,11,10], partial_rotary_factor: 0.25, rope_theta: 1e7}` | QSA 使用 `MRotaryEmbedding`（qsa.py 导入）并有 `supports_mrope` 校验（qsa.py L819–835）；纯文本路径 `Qwen4ExpForCausalLMConfig` 会剥掉 mrope 参数（`vllm/model_executor/models/config.py` 的 `_strip_qwen4_exp_mrope`） |
| 1M 上下文 | `max_position_embeddings: 1048576`（HF config）；recipe `context_length: 1048576` | `--max-model-len auto`（recipe 覆盖）：显存够就用满 1M，否则启动时下调并打日志；QSA 的 `max_seq_len_kv` 按 `max_model_len` 计算 |
| 视觉编码器 | `vision_config.model_type: qwen4_moe_vision`，27 层、hidden 1152、patch 16、spatial_merge 2；`image_token_id: 248056`、`video_token_id: 248057` | `Qwen4ExpForConditionalGeneration` 复用 **Qwen3-VL 视觉塔**（model.py L1063–1075："Qwen3-VL vision tower backed by the Qwen4Exp language model"）；`Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo)` + `Qwen3VLMultiModalProcessor`；`--language-model-only` 可跳过视觉塔省显存 |

补充：

- 多模态输入表格：`docs/models/supported_models.md` L665 `Qwen4MoeForConditionalGeneration | T + I+ + V+ | Qwen/Qwen4-35B-A3B, Qwen/Qwen4-35B-A3B-FP8`（`+` 表示非组合模态输入，图例见同文件 L527–545：T=Text、I=Image、V=Video）。
- 视频：模型卡给出 `--media-io-kwargs '{"video": {"num_frames": -1}}'` + 请求侧 `mm_processor_kwargs {"fps": 2, "do_sample_frames": True}`，并注明"目前仅 vLLM 支持"；长视频可把 `video_preprocessor_config.json` 的 `longest_edge` 调到 469762048（约 224k video tokens）。
- PLE / Engram（n-gram 表）：`ple_layer_ids: [2]`、`ngram_size: 3`、`ngram_vocab_size_base: 10000000`、`ple_embed_dim: 2048`、`split_ngram_parts: 128`；vLLM 侧 `docs/features/engram.md` L24–25 明确 `Qwen4MoeForConditionalGeneration` 走 `ple_layer_ids`（和 Qwen4Exp 同机制）；默认把 n-gram 表 offload 到 host RAM（recipe：FP8 20.5 GB / BF16 41 GB host）；`--engram-config '{"disk_offload": true}'` 可改为从 checkpoint 磁盘读；NVIDIA 上另有 host-staged embedding 路径（`vllm/models/qwen4_exp/nvidia/host_staged_embedding.py`）。PLE + PP>1 不允许。

---

## 8. 硬件、镜像与安装

官方 recipe（`recipes/models/Qwen/Qwen4-35B-A3B.yaml`，main `a12e661`）：

- `model_id`: `Qwen/Qwen4-35B-A3B`；默认变体 `Qwen/Qwen4-35B-A3B-FP8`；`architecture: moe`，`context_length: 1048576`。
- 镜像：NVIDIA `vllm/vllm-openai:qwen4`；AMD `vllm/vllm-openai-rocm:qwen4`；`install.pip: false`，note 为 "Use the dedicated Qwen4 image"。
- 硬件：`b300/gb200/h200` = verified；`h100/rtx_pro_6000` = supported；`dgx_spark_gb10/mi350x/mi355x/m890` = verified；`810e` = verified（TP2 + expert parallel）。
- 显存：FP8 ≥48 GB（权重 39.7 GB + host 20.5 GB n-gram 表）；BF16 ≥88 GB（72.7 GB + 41 GB host）。host RAM 另需运行余量。
- `base_args`: `--trust-remote-code --enable-prefix-caching`；默认策略 `single_node_tp`（TP 默认 1）。
- `--disable-flashinfer-autotune` 是官方 recipe 文本里的启动加速项（hopper/blackwell 覆盖）；新快照注册 `--enable-flashinfer-autotune`，`FlexibleArgumentParser` 的 `EnableDisableAction` 派生该 `--disable-` 别名，Oryn 原样传它。去掉可获最佳 prefill 速度。
- SM121（DGX Spark）：NVFP4 KV 不支持，改 `--kv-cache-dtype fp8`；统一内存场景 `--gpu-memory-utilization 0.75`。
- AMD：`VLLM_ROCM_USE_AITER=1`；MI350X/MI355X 的 FP8 命令用 `--quantization-config '{"moe":"mxfp4"}'` 在线把 routed experts 转 MXFP4；BF16 命令用 `--quantization mxfp4` + `--quantization-config '{"linear":{"activation":null,"weight":null}}'`；`--monokernel` 可把 decode（≤16 行）跑成 persistent kernel。
- 版本可用性：截至 2026-12-05，**没有任何已发布 tag 包含 Qwen4 支持**，因此 `pip install vllm`（0.34.x）没有该能力；只有 main（或专用 qwen4 镜像）可用。上游 main 依赖 `torch == 2.14.0`、`transformers >= 5.16.1, < 5.26.0`（`requirements/common.txt`）。

---

## 9. 对 Oryn 的具体影响（file:line 建议）

1. **升级 vLLM 锁定**：`docs/upstream-lock.json:4` 的 commit `ecd1e125…`（2026-10-23）早于 Qwen4 合入（`937ab38`，2026-12-04），必须升到 `>= 937ab38`（建议 main `a12e661` 或更新）并重算 archive/sha256；`docs/vllm-build-plan.json:18` 的 `TORCH_CUDA_ARCH_LIST=8.0;8.6;8.9;9.0;10.0;12.0` 可保留，但 Qwen4 官方支持矩阵不含 Ada/SM89（见 §8，`pending_verification`）。
2. **MTP 族识别**：`budian/speculation.py:49` 的 family 白名单需加入 `qwen4_moe`、`qwen4_moe_text`（字段 `mtp_num_hidden_layers` 已由 `:51` 覆盖）；`:140-144` 的 `names` 映射需加入 `qwen4_moe → ('qwen4_exp_mtp', 'Qwen4ExpMTP')`。另注意 `source_family_support()`（`:138` 起）假设 loader 位于 `model_executor/models/<module>.py`，而 Qwen4 的实现是包 `vllm/models/qwen4_exp/`（registry 值为 `"vllm.models.qwen4_exp"`），该探测逻辑会误判为不支持，需要按 registry 的模块串解析而不是拼 `model_executor/models/`。
3. **解析器**：`budian/protocol.py:30-37` 的 fallback 只认 `qwen3_coder` / `hermes` / `qwen3`；Qwen4 应解析为 `qwen4` / `qwen4`（同为 Qwen3-Coder XML 格式，但 parser 名不同，且 thinking 关闭语义按 `reasoning_effort`/`thinking`）。不要用 `qwen3_coder` 伪装。
4. **启动参数**：`budian/runtime.py:64-91` 缺少 Qwen4 必需的 `--trust-remote-code`（recipe `base_args`；tokenizer 参考实现依赖）与可选的 `--language-model-only`、`--enable-expert-parallel`、`--attention-config.indexer_kv_dtype`、`--quantization-config`。另外 `runtime.py:90` 会透传 `--attention-backend`，对 Qwen4 应跳过（QSA 硬绑定 backend，`qsa.py:386`）；`--moe-backend` 可保留，但除 recipe 写明的值外不应猜测。
5. **KV dtype 白名单**：`budian/config.py:302` 只允许 `auto/bfloat16/fp8/fp8_e4m3/fp8_e5m2`。Qwen4 原生 QAT 需要 `nvfp4`（且仅 `Qwen4MoeForConditionalGeneration` + SM100），而 `fp8_e5m2` 会被 QSA 拒绝（`NotImplementedError`）。建议按模型族扩展/收紧。
6. **量化插件冲突（条件性）**：`budian/vllm_quant.py` 的 `budian_mx` 会对 `Attention` 层返回 `Fp8KVCacheMethod`（KV 量化走 quant_config）；Qwen4 QSA 明确拒绝 `quant_config.kv_cache_scheme`（`qsa.py:753`）。因此**不要对 `qwen4_moe` 启用 budian_mx 的 KV 量化**，KV 走 `--kv-cache-dtype`。
7. **INT4 识别**：`budian/int4.py:27-30` 只识别 `quant_method in {"awq","gptq"}`；Qwen4 现存社区 INT4 是 compressed-tensors W4A16（`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`），当前会被判为"非 INT4/无量化"。是否支持该格式需先实机验证（`pending_verification`）。
8. **视觉入口**：`budian/vision.py` 只处理内联 base64 PNG/JPEG/WebP 图；Qwen4 的视频（`video_url` + `mm_processor_kwargs.fps`）与 `--media-io-kwargs` 路径在 Oryn 网关没有对应支持，1M/视频能力需要网关层改造或明确降级声明。
9. **adaptive MTP 默认值**：`budian/config.py:96` 默认 `mtp_adaptive_verification=True`。Qwen4 适用性 `pending_verification`（§2.4），建议先按 family 关闭，实机验证后再开（参考 `speculation.py:69-110` 对 hybrid attention 的族级特判写法）。

---

## 10. `pending_verification` 清单

以下项目**未能核实**（无 GPU、无已发布版本可装、或需要实机 forward）：

1. `pending_verification` — 哪个**已发布** vLLM 版本会包含 Qwen4 支持（当前最新 tag `v0.35.0rc1` 不含；main 合入不到 24 小时）。
2. `pending_verification` — Ada/SM89（L40S、RTX 6000 Ada）能否加载并跑通 Qwen4：官方 recipe 支持矩阵无 Ada；通用 INT4/Marlin 路径存在但无 Qwen4 实测。查过：recipe `hardware`/`variants`、`docs/models/supported_models.md`、`docs/design/attention_backends.md`、`vllm/models/qwen4_exp/*` 能力守卫。
3. `pending_verification` — Qwen4 MTP + adaptive verification 是否可开启（QSA builder 无 varlen cudagraph 覆盖；官方 recipe 未启用）。查过：`docs/features/speculative_decoding/adaptive_verification.md`、`vllm/config/vllm.py::_validate_adaptive_verification`、`vllm/models/qwen4_exp/nvidia/qsa.py`。
4. `pending_verification` — 社区 NVFP4 / W4A16 INT4 Qwen4 checkpoint 在 vLLM main 上的真实加载与数值/吞吐。查过：HF API 搜索、`modelopt` 相关代码路径。
5. `pending_verification` — 256 experts/top-8 在 Blackwell 上 `deep_gemm_mega_moe` vs 默认 FusedMoE 的实测差异（上游只有 kernel 单测，没有 Qwen4 的 benchmark 数据）。
6. `pending_verification` — Oryn `budian_mx` 量化插件与 Qwen4 QSA 的真实交互（代码层面已知拒绝 KV 量化方案，未实机触发）。
7. `pending_verification` — 1M 上下文在目标显存上的实际可实现长度、以及 `--max-model-len auto` 的下调行为与 Oryn `auto_fit_context` 的配合。
8. `pending_verification` — N-gram/PLE host 表在 Oryn 部署形态（单机 proot 网关 + 后端）下的 host RAM 预算与启动时间。

查过的来源（不含未访问项）：

- GitHub `vllm-project/vllm`：main clone（`a12e661`，2026-12-05T08:32:45Z，含全部源码与 docs 核对）、`commits?path=vllm/models/qwen4_exp`、contents API（`recipes/models/Qwen?ref=v0.34.0`、`vllm/parser/qwen4.py?ref=v0.35.0rc1`、`recipes/.../Qwen4-35B-A3B.yaml?ref=v0.35.0rc1`）、commit API（`ecd1e125`、`937ab38`）。
- vLLM 仓内文档：`docs/models/supported_models.md`、`docs/features/tool_calling.md`、`docs/features/reasoning_outputs.md`、`docs/features/speculative_decoding/adaptive_verification.md`、`docs/features/automatic_prefix_caching.md`、`docs/features/engram.md`、`docs/design/hisparse.md`、`docs/design/attention_backends.md`、`docs/design/cuda_graphs.md`、`docs/design/mm_processing.md`、`docs/design/torch_compile.md`。
- vLLM recipe：`recipes/models/Qwen/Qwen4-35B-A3B.yaml`（main；`date_added/date_updated: 2026-12-04`）。
- Hugging Face：`https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json`、`.../README.md`、`https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/raw/main/config.json`、`https://huggingface.co/api/models?search=Qwen4-35B-A3B&limit=50`。
- 本地：`upstream/archives/vllm-upstream.tar.gz`（`ecd1e125` 快照，grep 无 `qwen4_moe`/`Qwen4Moe`/`qwen4` parser/recipe）、`docs/upstream-lock.json`、`docs/vllm-build-plan.json`、Oryn 源码 `budian/*.py`。

未访问/未采信：vLLM GitHub Releases 页面正文（只核对了 tag 与 contents API）、Qwen 官方 blog、SGLang/TokenSpeed 文档。它们不作为本文结论依据。

---

## 11. 本地快照实测更正（2026-12-05，README 下方的 §1/§6 表述以此节为准）

为升级 `docs/upstream-lock.json`，本机实际下载并解压了两个 vLLM 快照做逐文件比对（旧：`upstream/archives/vllm-upstream.tar.gz`；新：`1c6a23c270ec8278efe23a0bdec04487c4718e5a` 的 codeload tar，55,347,100 B，sha256 `46b8237fa0babb6ddf73cd8ae6f67ee1196b942cf900a3379fc64bc2672641e3`）。以下事实来自本地源码树，比此前基于 API/网页的核对更硬，且修正了两处表述：

### 11.1 旧快照 `ecd1e125` 并非「没有 Qwen4」，而是缺 `qwen4_moe` 别名

- 旧树 `vllm/models/qwen4_exp/` 已存在（实验架构）：`Qwen4ExpForCausalLM`、`Qwen4ExpForConditionalGeneration`、`Qwen4ExpMTP`、QSA 内核、`ngram_embedding.py`、`ple.py`；`model_executor/models/registry.py:118,620,734` 已注册；`config/speculative.py:886-888` 已有 `qwen4_exp_mtp` 处理。
- 旧树缺的是**发布 checkpoint 的 `model_type` 别名**：HF `Qwen/Qwen4-35B-A3B` 声明 `model_type=qwen4_moe` / `qwen4_moe_text`，旧树 registry 只有 `Qwen4Exp*` 键，无法按 `architectures` 命中。
- 因此 §1 的结论要精确化为：**旧 pin 不能加载该 checkpoint，原因是 `qwen4_moe` 注册别名与 config 适配缺失，而不是整个 Qwen4 家族缺失。**

### 11.2 新快照的真正增量（`937ab38` 及之后）

- `vllm/model_executor/models/registry.py:649-655`：
  `"Qwen4MoeForConditionalGeneration": ("vllm.models.qwen4_exp", "Qwen4ExpForConditionalGeneration")`。
- `vllm/transformers_utils/config.py:447-456`：`qwen4_moe` 临时适配 —— 把 `model_type` 改写为 `qwen4_exp`，并把 `qwen4_moe_{section}` 配置键映射到 `qwen4_exp_{section}`（注释原文：Temporary adapter until Transformers supports qwen4_moe configs）。
- 结论：能加载该 checkpoint 的最小上游 commit 仍为 `937ab38`；Oryn 侧「引擎是否可用」的判定必须以**注册别名 + config 适配**为准（见 `budian/model_profile.py:engine_support()`）。

### 11.3 工具/推理解析器：注册键是 `qwen4`，文件名不是

- `vllm/tool_parsers/__init__.py:225` 注册键 `"qwen4"` → 文件 `qwen4_engine_tool_parser.py`。
- `vllm/reasoning/__init__.py:176` 注册键 `"qwen4"` → 文件 `qwen4_engine_reasoning_parser.py`。
- 旧快照没有这两个注册项（`grep '"qwen4"'` 无命中）。
- 因此 `--tool-call-parser qwen4` / `--reasoning-parser qwen4` 正确；但**任何按 `parser/qwen4.py` 之类路径做存在性探测的代码都会假阴性**，必须查注册键。

### 11.4 依赖与目录结构变化（requirements 实测 diff）

| 项 | 旧 `ecd1e125` | 新 `1c6a23c` |
|---|---|---|
| `requirements/common.txt` transformers | `>=5.16.1,<5.21.0` | `>=5.16.1,<5.26.0`（下界不变） |
| `requirements/cuda.txt` torch | `==2.14.0` | `==2.14.0`（不变） |
| torchaudio | `==2.11.0` | `==2.11.1` |
| torchvision | `==0.29.0` | `==0.29.2` |
| torchcodec | `>=0.14` | `>=0.16` |
| `requirements/kv_connectors_rocm.txt` | 无 | 有 |
| `vllm/config/cache.py` 的 KV dtype 取值 | — | 新增 `nvfp4` / `nvfp4_ds_mla` / `nvfp4_4over6`（`cache.py:53-66`） |

`vllm/models/qwen4_exp/` 目录在两次快照间重排：删除 `common/qsa_cache.py`、`common/qsa_indexer.py→`? （新增 `common/qsa_indexer.py`）、`amd/indexer_qsa.py`、`nvidia/indexer_qsa.py`；新增 `nvidia/ops/qsa_flashinfer.py`、`qsa_fp8.py`、`qsa_nvfp4.py`、`qsa_hisparse.py`、`mega_moe.py`、`host_staged_embedding.py`、`amd/qsa_indexer.py`。**任何按文件名做能力探测的代码都可能被这次重排打断。**

（更正：上一句「删除/新增」以 `diff -rq` 为准，`common/qsa_indexer.py` 与 `amd/qsa_indexer.py` 为新树新增，`indexer_qsa.py` 在两个子目录中被移除。）

### 11.5 树级规模与 Oryn 判定结果（实测）

- `diff -rq old/vllm new/vllm`：2,546 条差异（1,982 个同名文件内容不同 + 564 个仅单侧存在）。
- 新快照解压 186 MB / 旧快照 150 MB（不含 `.git`）。
- 用更新后的 `budian/model_profile.py:engine_support()` 实测：
  - 旧树 → `provides_support=False`，`reason=qwen4_moe_alias_missing`，缺 `qwen4_moe_alias`、`qwen4_moe_config_adapter`、`tool_call_parser`、`reasoning_parser`；
  - 新树 → `provides_support=True`，`reason=supported`，`missing=[]`。
- `pending_verification` 保持：以上均为源码级事实，**没有任何 GPU 实测**；性能、显存与 kernel 行为仍未验证。

# Qwen4-35B-A3B 在 RTX 4080 / 4090 / 5090 / RTX PRO 6000 上的支持矩阵（源码级取证）

状态：**源码级推算，未上机**（2026-12-05）。本机无 NVIDIA GPU，也没有可用于实测的显存；所有"能不能跑/最大上下文"都由 `/root/workspace/vllm-diff/new`（commit `1c6a23c270ec8278efe23a0bdec04487c4718e5a`）的代码门禁 + 显存算式推导，性能与真实可用性一律标 `pending_verification`。**不引用任何 benchmark。**

## 0. 一页结论表

假设：单卡、TP=1、无 CPU offload、运行时/激活预留 2.0 GiB（估算，见 §1.4）、权重按"GPU 常驻"计、n-gram 表按 recipe 默认放 host RAM。

| 卡 | 架构 | 显存 | 官方 FP8 权重（37.0 GiB） | 必须的量化 | 单请求最大上下文（估算） | 关键限制 |
| --- | --- | --- | --- | --- | --- | --- |
| RTX 4080 32GB | sm89 (Ada) | 29.8 GiB | **放不下**（37.0+2.0+0.06 > 29.8） | 必须 4-bit（≈17.0 GiB，社区 W4A16 类；**上游 Qwen4 未验证**） | bf16 KV ≈ **0.56M**；fp8 KV ≈ **1.13M**（封顶 1,048,576）；nvfp4 KV ≈ 2.0M（封顶 1M） | 无 MegaMoE（SM90/100 专属）；FP8 权重都装不下；4-bit 原生支持 pending |
| RTX 4090 48GB | sm89 (Ada) | 44.7 GiB | **放得下**（余 5.67 GiB 给 KV） | 官方 FP8 即可；要 1M 需 nvfp4 KV（Ada 门禁允许） | bf16 KV ≈ **0.30M**；fp8 KV ≈ **0.59M**；nvfp4 KV ≈ **1.06M → 1M** | 改装卡规格待实机确认；无 MegaMoE；nvfp4 KV 只在 head_dim=256 + QAT checkpoint 下允许 |
| RTX 5090 32GB | sm120 (Blackwell 消费级) | 29.8 GiB | **放不下** | 同 4080：必须 4-bit（≈17.0 GiB），或等 sm120 FP4 MoE/线性 kernel 的 Qwen4 验证 | bf16 KV ≈ **0.56M**；**fp8 KV ≈ 1.13M（封顶 1M）**；nvfp4 KV **不可用** | **sm120 上 QSA NVFP4 KV 直接 NotImplementedError**；无 MegaMoE；QSA FlashInfer prefill 不适用（只 SM100），走 Triton |
| RTX PRO 6000 Blackwell Max-Q 96GB | sm120 | 89.4 GiB | 放得下且余量 50.4 GiB | 无需量化（BF16 也行：67.7 GiB + 余 19.6 GiB） | bf16 权重：bf16 KV ≈ **1.03M（1M 差 0.36 GiB）**、fp8 KV 轻松 1M；FP8 权重：bf16 KV 1M 可行 | 96GB 规格按 Lead 给定、**待实机确认**；nvfp4 KV 不可用；无 MegaMoE |

一句话：**只有 4090 48GB（配 FP8、1M 需 nvfp4 KV）与 RTX PRO 6000 96GB（BF16/FP8 均可，1M 用 fp8 KV）能用官方 checkpoint 跑；4080/5090 必须依赖尚未验证的 4-bit 权重；sm120（5090、RTX PRO 6000）在任何情况下都不能用 Qwen4 的原生 NVFP4 KV cache。**

---

## 1. 统一算式（全部从源码/权重清单推导）

### 1.1 权重（GPU 常驻部分）

| 格式 | GPU 权重 | 来源 |
| --- | --- | --- |
| BF16 | 72.7 GB = **67.71 GiB** | 官方 vLLM Qwen4 recipe：BF16 变体 "72.7 GB model and 41 GB N-gram table" |
| FP8 | 39.7 GB = **36.97 GiB** | 同 recipe FP8 变体："39.7 GB model and 20.5 GB N-gram table" |
| 4-bit（估算） | ≈18.2 GB = **16.95 GiB** | (35B + 2B MTP) × 0.5 B ≈ 18.5 GB，取 Lead 给的 18.2 GB；**无官方 4-bit checkpoint** |

n-gram/PLE 表默认 offload 到 host：FP8 变体 20.5 GB、BF16 变体 41 GB host RAM（recipe；与 `docs/features/engram.md` 一致）。host RAM 必须额外覆盖它 + 运行时余量。

### 1.2 KV cache（10 个 full-attention 层）

HF `config.json`：`num_hidden_layers=40`，`layer_types` 每 4 层 1 个 `full_attention` → **10 层**；`num_key_value_heads=2`、`head_dim=256`。

- BF16 KV：`10 层 × 2(K,V) × 2 kv_heads × 256 × 2 B = **20,480 B/token**`
  → 16K=0.312 GiB；64K=1.25 GiB；256K=5.0 GiB；1M=**20.0 GiB**
- FP8 KV（e4m3，1 B）：**10,240 B/token** → 16K=0.156；64K=0.625；256K=2.5；1M=**10.0 GiB**
- NVFP4 KV：`nvfp4_kv_cache_full_dim(256) = 256/2 + 256/16 = 144 B`（每 K/V 单边、每 kv head；`vllm/utils/torch_utils.py:566-568`），QSA 的 `get_kv_cache_config` 用 `state_content_bytes = 2 * cache_head_size` 且 2 个 kv heads（`vllm/models/qwen4_exp/nvidia/qsa.py:963-979`）→ 每 token 每层 `2 heads × 2×144 B = 576 B`，10 层 = **5,760 B/token**（正好是 bf16 的 3.56 倍压缩，和 recipe 的 "about 3.6x" 吻合）
  → 16K=0.088；64K=0.352；256K=1.406；1M=**5.625 GiB**

（不含 indexer 的压缩 key 等辅助 cache，量级为每 token 几十字节×10 层，未做精确计入；见 §6。）

### 1.3 线性注意力状态：**也占 KV 池**

Qwen4 的 hybrid KV manager 把 GDN 状态作为 `MambaSpec` 与 attention KV 放在同一 `available_kv_cache_memory` 里分配（`vllm/v1/kv_cache_interface.py:549-575`：`MambaSpec.state_content_size_bytes = Σ prod(shape)×dtype_size`；Qwen4 在 `nvidia/model.py:1000-1030` 返回 **两个 MambaSpec**：GDN 层一份 + PLE short_conv 一份）。

按代码逐项算（TP=1、num_spec=0）：

- GDN 每层：
  - conv state：`conv_dim = 128×16×2 + 128×32 = 8192`，`conv_kernel-1 = 3` → 8192×3 = 24,576 元素，bf16 → 49,152 B（`mamba_utils.py:275-293`；`mamba_cache_dtype=auto` → conv 用模型 dtype bf16，`mamba_utils.py:88-137`）
  - ssm/recurrent state：`(num_v_heads=32, head_v_dim=128, head_k_dim=128)` = 524,288 元素，**float32**（HF `text_config.mamba_ssm_dtype="float32"`，`vllm/model_executor/models/config.py:1586-1603` 在 `mamba_ssm_cache_dtype=auto` 时把它写进 cache config；`config/cache.py:314` 默认 auto）→ 2,097,152 B
  - 每层 2,146,304 B × **30 层** = 64,389,120 B
- PLE short_conv（`ple_layer_ids=[2]` → 1 层）：`intermediate = hidden×hc_count = 2048×4 = 8192`，`conv_state_len = (ple_conv_kernel_size4-1)×ngram_size3 = 9`，`conv_kernel = 10` → 8192×9 = 73,728 元素 bf16 = 147,456 B（`nvidia/ple_layer.py:95-97,183-193`）
- **合计 64,536,576 B ≈ 61.5 MiB/seq ≈ 0.0601 GiB/seq**（无 MTP）
- 开 MTP=3 时 conv 维度 +3：30×(8192×3×2)=1,474,560 B + PLE(8192×3×2)=49,152 B → **≈63.0 MiB/seq ≈ 0.0615 GiB/seq**
- 若显式 `--mamba-ssm-cache-dtype bfloat16`，ssm 减半 → 约 31.5 MiB/seq；默认不走这条路（HF 声明 float32）。

线性状态是**每并发序列一份**，并占用 KV 预算；`--max-num-seqs` 大于 1 时按倍数扣。

### 1.4 单请求所需显存

`需要 = 权重 + 运行时预留(按 2.0 GiB 估) + 线性状态(每并发一份) + ctx × KV/token`

2.0 GiB 是估算（CUDA graph / 激活 / 调度器开销），实际随 `max_num_batched_tokens`、chunked prefill、视觉输入变化；本报告所有余量结论对 ±1 GiB 敏感，标 `pending_verification`。

---

## 2. 逐卡详解

### 2.1 RTX 4080 32GB（sm89 Ada，29.8 GiB）

- **权重**：BF16 67.7 GiB、FP8 37.0 GiB 都超过 29.8 GiB → 官方 checkpoint **都装不下**；必须 4-bit（16.95 GiB，估算）。4-bit 不是官方产物（Qwen 只发 BF16/FP8），存在的是社区 compressed-tensors W4A16 类 checkpoint，且 Qwen4 的 INT4 原生加载 `pending_verification`。
- **MoE**：无 MegaMoE（`vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:216-234`：非 SM90 且非 SM100 family → `NotImplementedError("DeepGEMM MegaMoE requires SM90 or SM100 GPUs.")`）；`--moe-backend deep_gemm_mega_moe` 在 sm89 上不可用。默认走标准 FusedMoE（`nvidia/model.py:341-350`）。
- **KV/上下文（4-bit 权重）**：`29.8 − 16.95 − 2.0 − 0.0615 = 10.79 GiB`
  - bf16 KV：10.79 GiB / 20,480 B = **0.56M tokens**（1M 需 20 GiB，不够）
  - fp8 KV：**1.13M → 受 `max_position_embeddings=1,048,576` 封顶，1M 可**（10.0 GiB ≤ 10.79）
  - nvfp4 KV：门禁允许 Ada（见 §3），5.625 GiB，1M 也可；但依赖 QAT checkpoint 且在 Ada 上完全未验证
- **风险**：Ada 无 FP8 tensor core 时的 FP8 线性/MoE 走的是 Marlin 类 dequant 路径（`vllm/model_executor/layers/quantization/fp8.py:146` min capability=75，含 `use_marlin` 分支），性能 `pending_verification`；30 层 GDN 的 fused kernel 要求 capability ≥ 8.0（`qwen_gdn_linear_attn.py:1178-1197`），Ada 满足。
- 结论：**只在"拿到并验证 4-bit checkpoint"的前提下能跑；官方 FP8/BF16 不可行。**

### 2.2 RTX 4090 48GB（sm89 Ada，44.7 GiB）

- **权重**：BF16 67.7 GiB 超；**官方 FP8 37.0 GiB 可放下**。
- **KV/上下文（FP8 权重）**：`44.7 − 36.97 − 2.0 − 0.0615 = 5.67 GiB`
  - bf16 KV：**0.30M**（300K）
  - fp8 KV：**0.59M**
  - nvfp4 KV：**1.06M → 1M 可行**（5.625 GiB ≤ 5.67），但要求 `cache_dtype=nvfp4` + 目标架构 `Qwen4MoeForConditionalGeneration`（QAT）且 Ada 实机未验证
- **MoE**：同 4080，无 MegaMoE；标准 FusedMoE（FP8 block 专家）。
- **风险**：48GB 4090 属于改装/非标准配置，实际可用显存、功耗、驱动支持需实机确认（`pending_verification`）；双卡/NVLink 不可假设。
- 结论：**能用官方 FP8 checkpoint 跑；1M 上下文要靠 nvfp4 KV（否则 ~300K/590K）。**

### 2.3 RTX 5090 32GB（sm120 Blackwell 消费级，29.8 GiB）

- **权重**：BF16/FP8 都放不下（同 4080）→ 必须 4-bit（16.95 GiB 估算；**上游未验证**）。
- **MoE**：无 MegaMoE（SM90/100 专属）；标准 FusedMoE。sm120 另有 `flashinfer_b12x`（SM12x CuteDSL fused MoE）与 `b12x`（SM12x FP4 MoE kernel）可选（`vllm/config/kernel.py:139-140,372-374`），但 Qwen4 + sm120 + FP4 专家是 `pending_verification`；`auto` 会选到什么同样待实机确认。
- **KV/上下文（4-bit 权重）**：`29.8 − 16.95 − 2.0 − 0.0615 = 10.79 GiB`
  - bf16 KV：**0.56M**
  - fp8 KV：**1.13M → 1M 可**（10.0 GiB ≤ 10.79）
  - **nvfp4 KV：不可用** —— `qsa.py:443-451` 要求 `cap.major ∈ (8,9,10)`，sm120 的 major=12 → `NotImplementedError("QSA NVFP4 is not supported on ...")`
- **QSA 其他 sm120 限制**：
  - FlashInfer QSA prefill 只在 SM100 family 启用（`vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py:20-39`）→ sm120 走 Triton QSA
  - FP8 KV 在 sm89+ 用 e4m3 reinterpret（`qsa.py:663-676`），sm120 满足；fused prepare 的 fp8 指针要求 ≥ sm89（`qsa.py:905-918`），sm120 满足
- 结论：**官方 checkpoint 不可行；4-bit 且 fp8 KV 下 1M 理论可行，但依赖未验证的 4-bit 加载与 sm120 内核路径。**

### 2.4 RTX PRO 6000 Blackwell Max-Q 96GB（sm120，按 96GB / 89.4 GiB）

- **权重**：BF16 67.7 GiB 与 FP8 37.0 GiB 都能放下。
- **KV/上下文**：
  - BF16 权重：`89.4 − 67.7 − 2.0 − 0.0615 = 19.64 GiB` → bf16 KV **1.03M（1M 需 20.0 GiB，差 0.36 GiB，需把余量压到 ~1.6 GiB 或改用 fp8 KV）**；fp8 KV 时 1M 很宽裕
  - FP8 权重：`89.4 − 36.97 − 2.0 − 0.0615 = 50.37 GiB` → bf16 KV **1M 可行**（20 GiB），fp8 KV 更宽裕
  - **nvfp4 KV 不可用**（sm120，major=12，同 §2.3）
- **MoE**：无 MegaMoE；标准 FusedMoE + 可选 b12x/flashinfer_b12x（SM12x FP4，未针对 Qwen4 验证）。
- **风险**：Max-Q 96GB 的规格（SM 号、实际可用显存、带宽/功耗）按 Lead 给定，属 `pending_verification`；96GB 卡在 1M 上下文 + 视觉输入时激活显存会显著高于 2 GiB 预留，需实测。
- 结论：**四卡里唯一能用官方 BF16 权重 + 1M 的组合（1M 配 fp8 KV，或 BF16 KV 下把运行时余量压到 ~1.6 GiB）；FP8 + 1M 也稳。**

---

## 3. 代码门禁清单（会直接抛错的组合）

| 组合 | 错误 | file:line |
| --- | --- | --- |
| sm89 / sm120 上用 `--moe-backend deep_gemm_mega_moe` | `NotImplementedError("DeepGEMM MegaMoE requires SM90 or SM100 GPUs.")` | `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:216-234` |
| 模型 dtype ≠ BF16（如 `--dtype float16`） | `NotImplementedError("Qwen4Exp QSA currently requires BF16")` | `vllm/models/qwen4_exp/nvidia/qsa.py:727-728` |
| KV dtype 不在 auto/bfloat16/fp8/fp8_e4m3/nvfp4（例如 `fp8_e5m2`） | `NotImplementedError("Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache")` | `qsa.py:434-437` |
| **sm120（major 12）上 `--kv-cache-dtype nvfp4`** | `NotImplementedError("QSA NVFP4 is not supported on ...")` | `qsa.py:443-451` |
| nvfp4 KV 但 head_dim ≠ 256 | `NotImplementedError("QSA NVFP4 requires head_dim=256")` | 同 §，`qsa.py:447-448` |
| nvfp4 KV + HiSparse | `NotImplementedError("QSA NVFP4 does not support HiSparse")` | `qsa.py:456-457` |
| 用 KV 量化插件（`quant_config.kv_cache_scheme`） | `NotImplementedError("Qwen4Exp QSA does not support KV quantization")` | `qsa.py:746-753` |
| `--decode-context-parallel-size > 1` / DCP | `NotImplementedError("Qwen4Exp QSA does not support decode context parallelism")` | `qsa.py:432-436` |
| PLE/QSA 模型 + `--enable-dbo` 或 `--ubatch-size > 1` | `NotImplementedError("Qwen4Exp PLE/QSA does not support dual-batch overlap or microbatching")` | `vllm/model_executor/models/config.py`（Qwen4ExpForConditionalGenerationConfig.verify_and_update_config，1622 起） |
| PP>1 + PLE 的 n-gram 表 | `NotImplementedError(... requires pipeline_parallel_size=1)` | 同上 |
| MegaMoE 专家格式不是 BF16 / 128×128 block-FP8 / MXFP8 / MXFP4 | `NotImplementedError("Qwen4Exp MegaMoE reads BF16, 128x128 block-FP8, MXFP8 or MXFP4 experts; ...")` | `vllm/models/qwen4_exp/nvidia/mega_moe.py:120-180` |

补充说明：

- MegaMoE 只可能在 `--moe-backend deep_gemm_mega_moe` 时启用（`models/qwen4_exp/nvidia/model.py:341-350`；`vllm/config/kernel.py:192 NATIVE_MEGA_MOE_BACKENDS = {"deep_gemm_mega_moe"}`）。**旧 Qwen4 服务默认不会走 MegaMoE；`auto` 也不会选它。**
- 即使显式选 MegaMoE，格式仍受限：block-FP8 专家会被在线 requant 成 MXFP8（`mega_moe.py:168-180`），BF16/MXFP8/MXFP4 原样。SM90 只允许 MXFP4 与 block-FP8（其余报错）。
- QSA 的 KV dtype 门禁在 impl 构造函数（`qsa.py:432-457`）与 `get_kv_cache_config`（`qsa.py:963-979`）两处；nvfp4 的 `state_content_bytes` 用打包后的 144 B/`head_size` 计算。

---

## 4. 与 Oryn 默认挂载的冲突点

1. **Oryn 把 Blackwell 的 NVFP4 KV 当作可用项**：`docs/nvfp4-compatibility.md` 的"Blackwell 优先 NVFP4"策略 + `budian/config.py:316` 现在接受 `nvfp4` KV；但 **sm120（RTX 5090 / RTX PRO 6000 Blackwell）在 Qwen4 上会被 `qsa.py:443-451` 拒绝**。`budian/hardware.py:198-206` 已有一条"SM120/121 必须回落 fp8"的告警，但判定口径是"major==10 才算允许"，比上游代码更严（上游 sm89 Ada 也被允许）；建议按 **QSA 代码门禁**（major ∈ {8,9,10} 且 head_dim=256）重写该判定，避免 Ada 被误报、sm120 被漏报。
2. **Oryn 的上下文估算只除 KV、未见扣线性状态**：`budian/hardware.py:213` 附近 `cap = remaining / (kv_per_token * max_num_seqs)`，`remaining = budget - weight_baseline`；而 Qwen4 每并发序列另有 **0.060–0.062 GiB** 的 GDN+PLE state（本报告 §1.3），并且 state 与 KV 共用同一 KV 池。`--max-model-len 270336` 等默认预算需要把 `linear_state_bytes_per_sequence` 计入 `remaining`，否则 32GB 卡会高估可用上下文。
3. **Oryn 上下文硬上限 264K**：`docs/adaptive-serving.md:16` 规定项目硬上限 264K（270336 token），而 Qwen4 原生 1,048,576。当前配置下 1M 能力被 Oryn 自己的策略挡掉；如果要在 4090/PRO 6000 上兑现 1M，需要放开或按模型族设置上限。
4. **`--attention-backend` 与 `--moe-backend` 透传**：`budian/runtime.py:89-90` 会透传两者。Qwen4 的 QSA 层硬绑定 backend（`qsa.py:866-868`、`961-962`），传 `--attention-backend` 对 QSA 无意义且可能触发后端校验；`--moe-backend deep_gemm_mega_moe` 在 sm89/sm120 会**直接启动失败**，建议按 `capability` 门禁：非 SM90/SM100 拒绝该值并回落到默认/`b12x`（sm120）。
5. **4-bit 路径没有官方权重**：Oryn 的 `budian/int4.py` 只认 awq/gptq，Qwen4 现存社区 INT4 是 compressed-tensors W4A16；4080/5090 的"可跑"完全建立在 Oryn 尚未验证的 4-bit 加载链条上（`pending_verification`）。

---

## 5. pending_verification 清单

1. `pending_verification` — 四卡真实启动/forward：本机无 GPU，全部由代码与算式推导；未跑任何 `vllm serve`。
2. `pending_verification` — Ada（sm89）上 FP8 权重（Marlin dequant 路径）与 Triton QSA/FP8 KV 的真实正确性、显存峰值与吞吐。
3. `pending_verification` — Ada 上 nvfp4 KV 的可用性：代码门禁允许（major 8、head_dim 256），但 QSA nvfp4 的 Triton kernel（`ops/qsa_nvfp4.py` 未加 capability 守卫）在 sm89 上没有实测记录，且要求 QAT checkpoint。
4. `pending_verification` — 4-bit Qwen4 checkpoint 在 vLLM main 的加载与正确性（官方只发 BF16/FP8）。
5. `pending_verification` — sm120 上 `b12x` / `flashinfer_b12x` FP4 MoE 与 Qwen4 的组合；`auto` 在 sm120 的 MoE backend 选择结果。
6. `pending_verification` — 4090 48GB 改装卡的实际可用显存/功耗；RTX PRO 6000 Blackwell Max-Q 96GB 的准确规格与可用显存。
7. `pending_verification` — 运行时预留 2.0 GiB 假设（激活、CUDA graph、视觉输入、chunked prefill 峰值）；1M 上下文下的真实峰值很可能更高。
8. `pending_verification` — indexer 辅助 cache（压缩 key / raw-key rings / HiSparse）的精确每 token 开销（本报告未计入，量级小）。
9. `pending_verification` — MTP 是否额外占用一层 KV：本报告按 HF 的 10 个 full-attention 层计；drafter 的 1 层 full-attention 是否需要独立 cache 取决于 V1 实现细节（代码中未见 `num_extra_kv_layers` 之类的显式字段）。

## 6. 证据与复现

- 源码树：`/root/workspace/vllm-diff/new`（commit `1c6a23c270ec8278efe23a0bdec04487c4718e5a`，无 `.git`，按解压树核对）。
- 本报告引用的关键位置（全部在 new 树内）：`vllm/models/qwen4_exp/nvidia/model.py`（306-350、930-1030）、`.../nvidia/qsa.py`（432-457、663-676、726-763、866-868、905-979）、`.../nvidia/mega_moe.py`（120-185）、`.../nvidia/ple_layer.py`（95-97、183-193）、`vllm/model_executor/layers/mamba/mamba_utils.py`（88-137、252-263、275-307）、`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`（1178-1197）、`vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py`（216-234）、`vllm/config/kernel.py`（139-140、192、372-374）、`vllm/config/cache.py`（310-317）、`vllm/config/speculative.py:527`、`vllm/model_executor/models/config.py`（1586-1603、1622 起）、`vllm/utils/torch_utils.py:566-568`、`vllm/v1/kv_cache_interface.py:549-575`、`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`。
- 数值：显存算式由上述常量手算（`20,480/10,240/5,760 B/token`、`61.5/63.0 MiB/seq`、`67.71/36.97/16.95 GiB` 权重、`29.80/44.70/89.41 GiB` 显存）。
- 未使用：任何 benchmark 数据、任何 GPU 实测、任何下载/解压/全量测试（遵守本机 11GB 内存限制与 Lead 的资源约束）。

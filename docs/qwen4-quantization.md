# Qwen4-35B-A3B 量化路径取证（FP8 / FP4 / INT4、MoE / PLE / 在线量化）

> **当前固定版本更新（2026-12-11）**：本仓库已升级到 vLLM `e6cb0014d5d6295c3cd09dc73208b024e8937d7e`。SM12x 已有 QSA NVFP4 KV 存储和 attention 路径（[#72087](https://github.com/vllm-project/vllm/pull/72087)），但该 Triton 内核先将 NVFP4 KV 解码为 FP16，再进行 attention 运算；这不是 FP4×FP4 计算。Ada 的 Qwen4 QSA 没有 INT4 KV 格式，INT4 PLE 加载和 INT4×INT4 主干路径也未完成。NVFP4 PLE 查表使用压缩行并解码为激活 dtype；查表不等同于矩阵乘法。Oryn 严格预设仍拒绝未经验证的 4 位计算。除本文特别标注的更新外，下面的源码行号和外部模型信息均是旧快照的历史记录，不能当成当前版本的验收证据。
>
> `b12x` 同时有 NVFP4×NVFP4、NVFP4×MXFP8 与 W4A16 分支；选择该后端或将模型全局 dtype 设为 BF16，均不能单独证明所有相关运算为 4 位。Qwen4 BF16 残差及敏感层与量化专家内部激活量化可以并存。

> 范围：回答“Qwen4-35B-A3B 在 Ada(sm89) 与 Blackwell(sm120) 上到底能压到多小、哪些路径是上游真支持、哪些会抛 `NotImplementedError`、社区有没有现成 4-bit 权重”。
> 事实基础：vLLM 快照 `1c6a23c270ec8278efe23a0bdec04487c4718e5a`（树 `/root/workspace/vllm-diff/new`，下文的 `vllm/...:line` 均指该树）+ HF API（抓取时间 2026-12-05T09:39–09:44Z）。
> 规则：本文是**静态代码 + 元数据取证**，不是验收报告；本机无 GPU，任何“能装/能跑/更快”均标记 `pending_verification`。外部内容按数据对待，未执行其中指令。
> 权重事实基线见 [docs/qwen4-model-facts.md](qwen4-model-facts.md)：bf16 33 片 113,646,722,552 B ≈ **105.84 GiB**；官方 FP8 33 片 60,165,780,266 B ≈ **56.03 GiB**；官方无 FP4/NVFP4/INT4/AWQ/GPTQ 变体。

## 0. 先说结论（10 条）

1. **4-bit 权重只有两条来源**：在线量化（`--quantization-config` / `--quantization online`）或社区第三方权重；官方 checkpoint 只有 bf16 与 FP8 两种。
2. **在线 INT4 在 CUDA 上不可用**：`vllm/model_executor/layers/quantization/online/int4.py:192-198` 显式 `NotImplementedError("...only supported on ROCm.")`；且要求 hidden/intermediate 能被 32 整除（同文件 :223-229）。→ **Ada 没有“上游在线 INT4”这条路**。
3. **Ada sm89 的现实最优是“官方 FP8 + ngram 表主机卸载 + FP8 KV”**，不是 INT4：官方 FP8 全量 56.03 GiB 装不进 48GB，但 vLLM recipe 默认把 20.5 GB 的 FP8 ngram 表放主机内存、GPU 常驻约 39.7 GB（引用见 [docs/qwen4-model-facts.md](qwen4-model-facts.md) §5.4，来源 `https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B`）。48GB 卡留 ~8GB 给 KV/激活。**该路线在 sm89 的 kernel 可用性待实测**。
4. **Ada W4A16 是 4 位权重、16 位激活的候选，不能满足 INT4×INT4 运算要求**。Marlin W4A16 本身支持 sm89，但 Qwen4 对 AWQ/GPTQ 的接入及目标预量化组合尚未验证；当前引擎没有已验证的 Qwen4 INT4×INT4 主干和 INT4 KV 完整路径。
5. **MegaMoE 只有显式 `--moe-backend deep_gemm_mega_moe` 才会启用**（`vllm/config/kernel.py:192`、`vllm/models/qwen4_exp/nvidia/model.py:341-350`）；`auto` 走标准 `Qwen4ExpSparseMoeBlock`（FusedMoE）。
6. **MegaMoE 只支持 SM90 / SM100 family**（`vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:227-238`）；SM120 用 MegaMoE 会 `NotImplementedError`。SM100 的 Qwen4 NVFP4 checkpoint 不应强制选择 MegaMoE：固定版本的 MegaMoE checkpoint 格式表未列出 NVFP4，需由标准 NVFP4 oracle 选择兼容后端，且实际内核仍待验证。
7. **MegaMoE 读不了官方 FP8 的 128x128 block-FP8 专家**：加载期自动重量化为 MXFP8 并打 warning（`.../nvidia/mega_moe.py:176-183`）；`--quantization-config '{"moe":"mxfp8"}'` 可显式选格式（同文件 :72、:141-184）。
8. **SM120 的 FP4 MoE 有 `b12x` / `flashinfer_b12x` 候选**。`b12x` 支持 NVFP4×NVFP4，也支持 W4A16/W4A8；具体运算随 checkpoint 激活格式、配置和后端选择变化，不能仅凭名称断言 W4A4。`flashinfer_b12x` 未纳入 NVFP4 auto 选择；形状及设备约束仍须核验。
9. **SM12x 支持 QSA NVFP4 KV 存储**：固定版本 `qsa_nvfp4_triton.py` 将选中的 NVFP4 KV 解码为 FP16，再计算注意力；这是量化缓存路径，尚非严格 FP4×FP4 计算。Ada QSA 不支持 INT4 KV。
10. **Qwen4 模型使用 BF16 dtype**；这限定残差及需保留精度的层，不排除专家算子内部将 BF16 输入量化为 FP4。实际算子精度必须逐路径验证。

## 1. 结论表：格式 × 硬件 × 支持度

判定口径：**代码事实**=源码明确支持/拒绝；**候选**=代码路径存在但 Qwen4 组合未实测；**未验证**=无上游证据。

| 量化格式 | sm89 (Ada 4090 48G) | sm100 (B200/B300) | sm120 (5090 / RTX PRO 6000) | 关键依据 |
|---|---|---|---|---|
| bf16 官方 | 可加载，105.84 GiB 装不下 | 可加载 | 可加载，32GB 装不下 | 权重事实 |
| 官方 FP8（128x128 block） | **候选**：标准 FusedMoE + FP8 oracle（TRITON/MARLIN 等候选，`:vllm/.../oracle/fp8.py:105-116`）；显存靠 ngram 主机卸载压到 ~39.7GB | **支持**：标准路径或 MegaMoE（block-FP8 会自动重量化 MXFP8） | **候选**：FP8 标准路径 + `--kv-cache-dtype fp8` | §4、§6 |
| 在线 MXFP8 `{"moe":"mxfp8"}` | 候选（docs 称非 SM100 走 w8a16 回退，`docs/features/quantization/online.md:65`） | 支持（MegaMoE SM100 可跑；w8a8） | 候选（w8a16 回退） | `docs/.../online.md:61-69` |
| 在线 MXFP4 `{"moe":"mxfp4"}` | **候选**：默认 activation=mxfp4，Ada 无对应后端；显式 `activation:null` 才可能落到 Marlin W4A16（`online/mxfp4.py:155-197`、`oracle/mxfp4.py:505-517`） | 支持（MegaMoE MXFP4） | **候选**：显式 `--moe-backend b12x` 走 W4A16/W4A8 | §2、§6 |
| 在线 NVFP4 `{"moe":"nvfp4"}` | 候选：Marlin W4A16 路径存在（`oracle/nvfp4.py` MARLIN，`marlin_moe.py:608-610`） | 候选：标准 NVFP4 oracle，具体后端及激活精度待实测 | 候选：`b12x` + NVFP4 权重，具体激活精度待核验 | §6 |
| 在线 INT4 `int4_per_group_32` | **不可行**（CUDA 直接 NotImplementedError，`online/int4.py:192-198`） | 不可行 | 不可行 | §5 |
| 社区 ModelOpt NVFP4 | 未验证（ModelOpt 方法 + Marlin 可能，但 Qwen4 组合未测） | 候选（标准 NVFP4 oracle；不能强制 MegaMoE） | 候选：`--moe-backend b12x`，仍需 GPU 验证 | §7 |
| 社区 compressed-tensors W4A16 | **唯一现实 4-bit 候选**（Marlin W4A16 支持 sm89；Qwen4 未验证） | 候选 | 候选（b12x W4A16） | §5、§7 |
| 社区 GPTQ / AWQ | 未验证/高概率不可行（qwen4_exp 无专门代码，§3） | 未验证 | 未验证 | §3、§7 |
| GGUF | vLLM 不支持 GGUF 加载（llama.cpp 生态） | — | — | 上游 vLLM 无 GGUF 权重加载器 |

> 表中“支持/候选/不可行”是**代码层判定**；凡未在 GPU 上跑过的组合，一律不得在 Oryn 里写成“已验证”（本机无 GPU）。

## 2. 在线量化：机制、schema、CLI

### 2.1 机制（对 Qwen4 生效的部分）

- 入口：`--quantization-config`（`vllm/engine/arg_utils.py:995-998`），字段类型 `dict | QuantizationConfigArgs | None`（`vllm/config/model.py:292-295`）；可与 `--quantization online` 或某个 scheme 名搭配。
- 配置源：`OnlineQuantizationSource = {linear, moe, targets}`（`vllm/model_executor/layers/quantization/online/base.py:100-106`）；MoE 派发表 `_ONLINE_MOE_METHODS` 含 FP8（per-tensor/per-block/per-channel）、MXFP8、MXFP4、INT8、**int4_per_group_32**、NVFP4、LUT-B（同文件 :123-133）。
- 共享专家：在线量化器只注册了 MXFP4 一种（`online/base.py:138-142` `ONLINE_SHARED_EXPERT_QUANTIZERS = {kMxfp4Static: mxfp4_quantize}`）；但 **Qwen4 的 sigmoid-gated 共享专家默认不融合**（`vllm/models/qwen4_exp/nvidia/mega_moe.py:9-11`），所以它本来就走独立 BF16 MLP，不受在线 MoE 量化影响（除非 fused shared experts 被启用）。
- 官方文档给了 schema 与 CLI 两种写法（`docs/features/quantization/online.md:89-99`、:112-117）：
  ```yaml
  quantization_config:
    linear: {weight: <name>, activation: <name>, hadamard_size: 32}
    moe:    {weight: <name>, activation: <name>}
    ignore: [<layer-name-or-regex-or-fnmatch>]
  ```
  ```bash
  vllm serve <model> --quantization-config '{"moe":{"weight":"mxfp4","activation":null}}'
  vllm serve <model> --quantization-config.moe.activation mxfp8
  ```
- 已量化 checkpoint 的**再量化**组合（`docs/.../online.md:170-180`）包含：“Serialized FP8 MoE（动态激活；fp8 / compressed-tensors / Quark，per-tensor/per-channel/block）” → 任意在线 MoE 方法；这条是“官方 FP8 权重 + `{"moe":"mxfp4"|"mxfp8"}`”的依据（目标硬件约束仍生效）。
- 官方权重文件里 ngram/PLE 表是**被 FP8 化的**（官方 `fp8_config.json` 的 `modules_to_not_convert` 只排除 `...ple.conv1d/key_proj/value_proj`、`embed_tokens`、`visual.*`、`mtp.fc_embedding` 等小项，见抓取缓存 `/tmp/hfq4/fp8_config.json`），所以“FP8 56.03 GiB 里有 ~20.5 GB 是 ngram 表”与 recipe 的 39.7 GB GPU + 20.5 GB host 拆分一致（`docs/qwen4-model-facts.md` §5.4）。

### 2.2 与 Qwen4 的交界

- MegaMoE 路径下，在线配置只会被解析成 **mxfp8 或 mxfp4**：`_ONLINE_FORMATS = {kMxfp8Static: MEGA_MOE_MXFP8, kMxfp4Static: MEGA_MOE_MXFP4}`（`mega_moe.py:72`）；问其它格式直接 `NotImplementedError`（`:163-167`）。
- 标准路径下，在线配置作用于 `RoutedExperts`/`LinearBase`（`online/base.py:100-150`），Qwen4 的 `Qwen4ExpSparseMoeBlock` 继承 `Qwen3NextSparseMoeBlock`，其内部就是 FusedMoE（`vllm/models/qwen4_exp/nvidia/model.py:181`），因此通用在线 MoE 方法可进入 FusedMoE；**但 Qwen4 的 QSA / linear_attn / hyperconnection / PLE 不走这条通用线性路径**（见 §3）。
- **MTP drafter 不吃在线配置**：`mega_moe.py:9-10` 注释“The MTP drafter's config does not carry the online config, so its experts take the default format”；即 MTP 层专家格式只能来自 checkpoint（官方 FP8 → block-FP8 → MXFP8 重量化或显式格式）。

## 3. 模块级支持矩阵（对 Qwen4Exp 真正生效的量化方法）

`qwen4_exp` 里出现过的量化配置类型只有：`Fp8Config`、ModelOpt（`ModelOptQuantConfigBase` / `ModelOptMixedPrecisionConfig`）、`CompressedTensorsConfig`、`INCConfig`、`QuarkConfig`、`NvFp4EmbeddingMethod`（全仓 grep 计数；**没有** awq/gptq/int4/w4a16 的任何引用）。分模块：

| 模块 | 支持的量化/格式 | 关键 file:line | 备注 |
|---|---|---|---|
| 路由专家（MegaMoE 路径） | BF16 / 128x128 block-FP8 / MXFP8 / MXFP4；在线可强制 mxfp8/mxfp4 | `nvidia/mega_moe.py` 的 `_SHARD_TENSORS`、`_ONLINE_FORMATS` | 固定版本的 Qwen4 MegaMoE checkpoint 格式表未列出 NVFP4；block-FP8 会在加载期重量化 MXFP8 |
| 路由专家（标准 FusedMoE 路径） | 由 `vllm_config.quant_config` 决定，MegaMoE 之外一切走 FusedMoE 通用 oracle（FP8/MXFP4/NVFP4/WNA16…） | `nvidia/model.py:341-350`；`fused_moe/oracle/*.py` | 这是 `auto` 默认路径；Qwen4 未对任何量化格式做额外拒绝 |
| 共享专家 | 不融合时是独立 BF16 MLP；融合时（EPLB/FSE）在线只有 MXFP4 量化器 | `mega_moe.py:9-11`；`online/base.py:138-142` | 官方 FP8 也不量化 shared_expert（`modules_to_not_convert`） |
| QSA 注意力 | 模型 dtype 必须 BF16（`:728`）；KV 白名单 auto/bf16/fp8/fp8_e4m3/nvfp4（`:436-439`、`:728-751`）；qkv_proj 用 `without_modelopt_fp4(quant_config)`，o_proj 用原 quant_config | `nvidia/qsa.py:728-763`、`:798-812`；`nvidia/model.py:107-113` | `without_modelopt_fp4()` 只把 `modelopt_fp4` 变成 None，其它配置原样传入；QSA 有独立 FP8/NVFP4 权重路径（`nvidia/ops/qsa_fp8.py`、`qsa_nvfp4.py`） |
| linear_attn（Gated DeltaNet） | 继承 `QwenGatedDeltaNetAttention`，走 vLLM 通用线性量化；官方 FP8 权重把这些层排除（`linear_attn.conv1d/in_proj_*/out_proj` 在 `modules_to_not_convert`） | `nvidia/model.py:306-314` | 4-bit 社区权重需自己覆盖这些张量，未验证 |
| hyperconnection（GatedResidual） | **硬编码 BF16**：`quant_config=None` | `nvidia/hyperconnection.py:116,138,147` | 任何量化方案都保留 BF16，约占小头 |
| ngram / PLE embedding | `ple_embedding_dtype` 支持 `nvfp4` / `float8_e4m3fn`（`common/ngram_embedding.py:209-216`）；checkpoint 配置识别 ModelOpt（FP8/NVFP4）、CompressedTensors、INC、Quark、Fp8；Quark 下表保持 BF16（`:220-273`） | `common/ngram_embedding.py:194-273`；`nvidia/ngram_embedding.py:429-433`；测试 `tests/models/qwen4_exp/test_ple.py:909,1426` | **这是 4-bit 省钱的最大杠杆**：20.48B 参数表，bf16≈41GB / fp8≈20.5GB / nvfp4≈10.2GB；还可主机卸载（`nvidia/ngram_embedding.py:436-457` 的 pinned-host/disk/pool 变体） |
| MTP（1 层） | 只按 checkpoint 格式跑；不吃在线配置 | `mega_moe.py:9-10`；`nvidia/mtp.py` | 官方 FP8 → 其 MoE 专家同样需要 MXFP8 重量化（MegaMoE 路径） |
| 视觉编码器 | 官方 FP8 不量化 vision（`visual.patch_embed/pos_embed` 在排除表）；通用线性量化可覆盖 | `fp8_config.json`（抓取缓存） | 视觉不是本轮瓶颈 |

## 4. 两条 MoE 路径的判定（MegaMoE vs 标准 RoutedExperts）

| | MegaMoE 路径 | 标准 FusedMoE 路径 |
|---|---|---|
| 触发条件 | `vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS`（=`{"deep_gemm_mega_moe"}`，`vllm/config/kernel.py:192`；分派 `vllm/models/qwen4_exp/nvidia/model.py:341-350`） | 其余所有取值（含默认 `"auto"`，`config/kernel.py:350`） |
| 设备门槛 | SM90 或 SM100 family（`vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py`）；固定版本 Qwen4 MegaMoE checkpoint 格式表未列出 NVFP4 | 由 FusedMoE oracle 按权重/激活与设备选后端（marlin/b12x/triton/cutlass/flashinfer…） |
| 支持的专家格式 | `_SHARD_TENSORS = {bf16, fp8_block, mxfp8, mxfp4}`（`mega_moe.py:66-71`）；其它配置抛 `NotImplementedError`（`:108-138`） | 取决于 quant_config + oracle；Qwen4 代码不再额外限制 |
| 在线量化 | 只接受 mxfp8 / mxfp4（`mega_moe.py:72`、`:141-184`）；block-FP8 自动重化 MXFP8（`:176-183`） | 在线 MoE 方法清单（`online/base.py:123-133`） |
| Qwen4 额外约束 | 共享专家不融合、独立 aux stream（`mega_moe.py:9-11`）；MTP 不吃在线配置（`:9-10`） | QSA/linear_attn/hyperconnection 等自定义模块另算（§3） |

**结论**：`auto` 在 SM100 上**不会**自动变 MegaMoE；要用 MegaMoE 必须显式 `--moe-backend deep_gemm_mega_moe`。SM120 上 MegaMoE 直接被门禁拒绝，只能走标准 FusedMoE（此时 `b12x`/`flashinfer_b12x` 才是 FP4 的可用内核族）。

## 5. Ada sm89：INT4 现实路径结论

**结论：不可行（上游在线 INT4）/ 仅通用 W4A16（Marlin）候选。**

1. **在线 INT4 明确不可用**：`online/int4.py:184-198` 的 `Int4PerGroup32OnlineMoEMethod.__init__` 在非 ROCm 平台直接
   `raise NotImplementedError("Online int4_per_group_32 MoE quantization is currently only supported on ROCm.")`；
   且要求 hidden/intermediate 能被 group=32 整除（`:223-229`）。
2. **W4A16 Marlin 内核本身支持 Ada**：`marlin_moe.py:552` `p.has_device_capability((7, 5))`；它支持 `mxfp4/nvfp4/int4_w4a16`、`int8_w8a16`、`fp8_w8a16`（`:531-535`、`:608-610`）；WNA16 oracle 在 CUDA 上选 `MARLIN` / `BATCHED_MARLIN`（`oracle/int_wna16.py:78-79,181-182`，选择函数 `:429`）。
3. **256 experts、top-8、shared expert 不是 kernel 限制**：Marlin MoE 对专家数/top-k 是通用的；Qwen4 的 `Qwen4ExpSparseMoeBlock` 就是 FusedMoE 包装（`nvidia/model.py:181`），共享专家独立（不融合）；专家 intermediate=512 可被 16/32 整除，Marlin 只做 padding（`marlin_moe.py:763-776`；`oracle/int_wna16.py:214-217`）——**形状本身不阻塞，但 Qwen4 组合未实测**。
4. **AWQ/GPTQ 结论：未验证（高概率不可行），不能作为 Ada 默认**：`qwen4_exp` 内没有任何 awq/gptq/int4/w4a16 的专门代码；Qwen4 的 QSA/linear_attn/hyperconnection/PLE 都有各自的量化处理（§3），社区 AWQ/GPTQ 权重很难覆盖这些张量；社区里 AWQ 只有 2 个 0 下载仓库（§7）。
5. **Ada 48GB 现实最优**：官方 FP8（GPU 常驻约 39.7GB）+ ngram 表主机卸载（FP8 20.5GB）+ `--kv-cache-dtype fp8`；KV 估算 bf16 20,480 B/token → fp8 约 10,240 B/token（32K≈0.31GB、128K≈1.25GB、256K≈2.5GB），48GB 留 ~6-8GB 余量；**该组合需实测**。
6. **Ada 32GB（4080）**：39.7GB 权重装不下，必须 4-bit。粗算 4-bit 全量：ngram 表 20.48B→nvfp4≈10.2GB、LM 35B→4bit≈17.5GB、MTP 2B→≈1GB，合计 ≈28.7GB（估算，非实测）；仍建议 ngram 主机卸载（10.2GB host）后 GPU 常驻 ≈18.5GB。**无官方 4-bit 权重，只能等社区 W4A16 checkpoint 验证**。

## 6. sm120：b12x / flashinfer_b12x 细节

- **设备**：`b12x` 要求 `current_platform.is_cuda() and is_device_capability_family(120)`（`vllm/model_executor/layers/fused_moe/b12x.py:581-591`）；`flashinfer_b12x` 文档写明 SM120/SM121（RTX Pro 6000 / DGX Spark，`.../experts/flashinfer_b12x_moe.py:30-43`）。
- **b12x 权重/激活组合**（`b12x.py:612-623`）：`(MXFP4, MXFP8)`、`(MXFP4, None)`、`(NVFP4, NVFP4)`、`(NVFP4, MXFP8)`、`(NVFP4, None)`；模式表见 `:36-46`（W4A16/W4A8/NVFP4）。形状约束：`mxfp4` 要求每 rank intermediate 能被 32 整除（`:554-559`）；W4A8 要求 hidden 能被 256 整除、intermediate 能被 32 整除，且激活仅 SiLU/SiTU（`:560-576`）；不支持专家 bias（`:531`）；输入输出 dtype 仅 fp16/bf16（`:533`）；**不支持 EP/all2all，TP=1**（`:634-643`）。
- **flashinfer_b12x**：只支持 NVFP4（`flashinfer_b12x_moe.py:43`、`:58-59`），BF16 hidden 在 kernel 内量化（`:36-37`），激活支持 SILU/GELU_TANH/RELU2_NO_MUL（`:46-50`）；**NVFP4 的 auto 选择里被排除**，需显式 `--moe-backend flashinfer_b12x`（`oracle/nvfp4.py:250-251` 注释）。
- **Qwen4 能否接上**：标准路径使用 FusedMoE，`moe_backend=b12x` 是候选；实际加载、算子分派和数值正确性尚未在本项目 GPU 上验证。
- **NVFP4 KV 的存储与计算**：固定版本中的 SM12x Triton QSA 支持 NVFP4 KV 存储，读取后解码为 FP16 再计算注意力。安装的 vLLM 必须包含相应实现；这一存储路径不能作为 FP4×FP4 attention 的证明。
- **显存**：官方 FP8 56.03GiB 在 5090 32GB 上不可行（即使 ngram 卸载，GPU 仍约 39.7GB）；RTX PRO 6000（大显存）可考虑 FP8。5090 要靠社区 NVFP4 checkpoint（ngram nvfp4≈10.2GB + 4bit LM≈18.5GB 的估算）或进一步主机卸载。

## 7. 社区权重（HF API 快照 2026-12-05T09:39–09:44Z）

| repo | 更新时间(UTC) | 下载 | 元数据 | 判断 |
|---|---|---|---|---|
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 2026-12-03T19:07 | 6,481 | `quant_method=modelopt`、tags `modelopt` | sm100/sm120 的 NVFP4 数据源候选（vLLM 加载未验证） |
| `local-inference-lab/Qwen4-35B-A3B-NVFP4` | 2026-12-04T16:19 | 1,259 | `modelopt`、tags `nvfp4` | 同上 |
| `kaushikvira/Qwen4-35B-A3B-nvfp4-basalt` | 2026-12-05T06:23 | 53,958 | tags `nvfp4`，finetune 血缘 | 微调/衍生，非官方 baseline |
| `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` | 2026-12-04T05:47 | 827 | `quant_method=compressed-tensors` | **Ada 4-bit 首选候选**（W4A16 + FP8 PLE；未验证） |
| `ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound` | 2026-12-04T12:33 | 405 | compressed-tensors | Ada 候选（未验证） |
| `Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency` | 2026-12-04T15:17 | 133 | compressed-tensors | Ada 候选（未验证） |
| `palmfuture/Qwen4-35B-A3B-GPTQ-Int4` | 2026-12-04T09:05 | 228 | `quant_method=gptq`、bits=4 | GPTQ 路线，Qwen4 兼容未验证 |
| `OpenTensorLab/Qwen4-35B-A3B-GPTQ` | 2026-12-04T11:37 | 87 | gptq | 同上 |
| `halofx/Qwen4-35B-A3B-INT8-W8A16-GPTQ` | 2026-12-04T09:14 | 121 | compressed-tensors | 8-bit，不解决 48GB 问题 |
| `HDCharles/Qwen4-35B-A3B-NVFP4-awq` | 2026-12-05T02:26 | 0 | compressed-tensors | 0 下载，不建议 |
| `Brian6145/Qwen4-35B-A3B-AWQ-INT4` | 2026-12-05T09:36 | 0 | 无 tags | 新建仓库，未验证 |

- 检索计数：`-NVFP4` 50（上限）、`-INT4` 14、`-GPTQ` 10、`-W4A16` 30、`-AWQ` 2、`-FP8` 32；`-FP4` 与 `-MXFP4` 两次查询均连接超时 → **pending**。
- 所有社区权重均为第三方，非 Qwen 官方；结合 §5，**不得默认 Oryn 能加载**，需按仓库 README 的 vLLM/transformers 兼容声明逐项实测。

### 7.1 2026-12-13：`zerobudian` 社区转换

| 仓库 | 格式 | 计划大小 | 当前状态 |
|---|---|---|---|
| `zerobudian/Qwen4-35B-A3B-NVFP4` | compressed-tensors `nvfp4-pack-quantized`，W4A4，group 16 / E4M3 scale | 33.43 GiB / 33 shards | 元数据完整；权重分片在核对时尚未上传（`resolve` 404）；PLE 表为 128 个 packed NVFP4 shards |
| `zerobudian/Qwen4-35B-A3B-INT4` | compressed-tensors `pack-quantized`，W4A16，group 128 / BF16 scale | 31.07 GiB / 33 shards | 同上；严格 Oryn 预设按 W4A16 拒绝；INT4 PLE 无固定 vLLM loader |

这两个仓库都是私有仓库，Oryn 不会自动下载；需要显式设置 `repository.repo_id` 并提供 HF token。

**NVFP4 PLE 兼容性。** 固定 vLLM 的 PLE loader 期望
`ngram_embedding.shard_<i>.weight`、`shard_<i>.weight_scale` 和每层一个
`ngram_embedding.weight_scale_2`；该 checkpoint 使用
`shard_<i>.weight_packed`、`shard_<i>.weight_scale` 和每 shard 的
`shard_<i>.weight_global_scale`。直接加载会在 PLE 阶段失败。可用：

```bash
# 1) 检查并在 config.json 声明 nvfp4 PLE（自动备份 config.json）
python tools/prepare_qwen4_ple_checkpoint.py --checkpoint /path/to/NVFP4
python tools/prepare_qwen4_ple_checkpoint.py --checkpoint /path/to/NVFP4 --apply

# 2) 在独立 vLLM 源码树应用默认关闭的命名/global-scale 兼容补丁
python tools/apply_upstream_patches.py --patch qwen4-ple-checkpoint-compat --source /path/to/vllm
python tools/apply_upstream_patches.py --patch qwen4-ple-checkpoint-compat --source /path/to/vllm --apply
# 重新构建/安装后再启动；不要对正在运行的实例热改源码
```

补丁把 `weight_packed` 当作 `weight`，并要求所有 shard 的
`weight_global_scale` 相同；它把倒数写入 `weight_scale_2`（compressed-tensors
存的是 encode scale，PLE decode 需要乘数）。不同 shard 的 global scale
不一致时会拒绝加载，而不是猜测。

**INT4 PLE。** 固定 vLLM 只有 unquantized / FP8 / NVFP4 PLE 方法，没有 INT4
方法。INT4 仓库的 `ple_manifest.json` 在核对时还是 NVFP4 仓库的同一 blob
（group 16 / E4M3 / `weight_global_scale`），与 INT4 README 的 group 128 /
BF16 描述不一致。启用前必须修正 manifest，并把 PLE 替换为源 FP8 表或转换成
NVFP4；否则只能使用 plain vLLM 并接受 PLE 不被识别。

**边界：** 以上均为元数据/源码级检查；没有权重、GPU 或真实 engine。NVFP4
W4A4 在 SM12x 的 QSA 仍将 KV 解码为 FP16 做 attention，不能据此宣称全链路
FP4 计算已验收。

## 8. 历史 argv 草案（全部 pending_verification）

以下命令是旧快照的研究记录，包含 FP8 KV、在线重量化等组合，不是本项目要求的 Ada INT4 / Blackwell NVFP4 严格预设。请以项目自检与本文顶部的当前版本更新为准。

**sm100 B200/B300（官方 FP8 + MegaMoE MXFP8）**
```bash
vllm serve Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code \
  --moe-backend deep_gemm_mega_moe \
  --quantization online --quantization-config '{"moe":"mxfp8"}' \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```
注意：不传 `--quantization-config` 时，block-FP8 专家会自动重化 MXFP8 并打 warning（`mega_moe.py:176-183`）；`mxfp8` 与 `mxfp4` 二选一。

**sm120 5090 / RTX PRO 6000 Max-Q（社区 ModelOpt NVFP4 + b12x + FP8 KV）**
```bash
vllm serve <社区 ModelOpt NVFP4 repo> --trust-remote-code \
  --moe-backend b12x --kv-cache-dtype fp8
```
官方 FP8 起步 + 在线转 NVFP4（依赖 FP8→NVFP4 再量化 + b12x，未实测）：
```bash
vllm serve Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code \
  --moe-backend b12x --quantization online \
  --quantization-config '{"moe":"nvfp4"}' --kv-cache-dtype fp8
```
`flashinfer_b12x` 仅在确认安装了 FlashInfer b12x（PR #3080）后显式选；NVFP4-only。

**Ada 4090 48GB（官方 FP8 + ngram 主机卸载 + FP8 KV）**
```bash
vllm serve Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code \
  --kv-cache-dtype fp8 --max-model-len <按实测显存定> \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```
（ngram/PLE 的主机卸载按 PLE 默认 host-offload 行为；具体开关名 pending。39.7GB GPU + 20.5GB host 来自 recipe 对 FP8 的描述。）

**Ada 32GB（4080）**：FP8 39.7GB 不可行；只能 4-bit（社区 W4A16，未验证）或 ngram nvfp4 + 4-bit LM（无现成官方权重）→ 实验性质。

## 9. Oryn 历史对照（旧版 file:line）

下表记录取证时的历史代码，不代表当前工作分支。当前 `budian/int4.py` 已扩展为声明格式识别和候选路径报告；所有候选仍需要实际引擎与 GPU 验证。

| 位置 | 现状 | 对 Qwen4 的结论 |
|---|---|---|
| `budian/vllm_quant.py:17-27` | `BudianMixedConfig` 硬编码 ModelOpt MXFP8 权重 + FP8 KV，`get_min_capability=80` | 不适用：无法表达官方 128x128 block-FP8 专家；也不能表达 PLE/ngram、QSA、linear_attn、hyperconnection |
| `budian/vllm_quant.py:50-67` | MoE 只支持 MXFP4/ModelOpt MXFP8；linear 只 MXFP8/FP8 | Qwen4 的 PLE 有独立 NVFP4/FP8 路径（`common/ngram_embedding.py:194-273`），不会被该 config 触发 |
| `budian/int4.py:20-27` | 只认 `quant_method ∈ {awq,gptq}` 且 bits=4 | 官方权重永远 None；社区 compressed-tensors W4A16 与 ModelOpt nvfp4 均识别不到 → 需扩展白名单并加“上游是否支持”探测 |
| `budian/native_loading.py` | **文件不存在**（任务引用有误） | 实际在 `budian/model.py:35 native_loading()`；消费点 `model.py:243`、`runtime.py:216,249`、`worker.py:25`、`cli.py:433` |
| `budian/rtx_vllm_linear.py:12-33` | MXFP8 线性 kernel 选择（marlin/b12x/flashinfer） | 只覆盖 MXFP8 linear；Qwen4 的 QSA/linear_attn 不在其中，PLE 需单独走 nvfp4 |
| `budian/rtx_policy.py:41-47` | `ADA → {mxfp4_moe: marlin, mxfp8_linear: marlin}`；`RTX_BLACKWELL → mxfp4_moe: (b12x_bf16, flashinfer_cutlass_bf16, marlin)` | 方向与上游一致（Ada 无 FP4 内核，只能 Marlin W4A16；sm120 可 b12x），但 **Qwen4 的标准路径应通过 `--moe-backend` 表达**，不要再替换 ModelOpt 方法 |
| `budian/rtx_kernels.py:63-65` | 后端名 `marlin` / `b12x_bf16` / `flashinfer_cutlass_bf16` | 需与上游 `Mxfp4MoeBackend` 名称对齐（`oracle/mxfp4.py:400-448`） |

结论：Oryn 需要新增“Qwen4 量化策略”决策层（按 profile 选择 官方 FP8 / 在线 mxfp8-mxfp4 / 社区 4bit / PLE dtype / KV dtype），把 `int4.py` 改成“格式识别 + 上游支持探测 + pending 状态”，并且**不得把社区权重或未实测组合写成“已验证”**。

## 10. 待实测 / pending_verification

1. sm89 上官方 block-FP8 MoE 的后端选择与可用性（`oracle/fp8.py:105-116` 的 TRITON/MARLIN 候选是否覆盖 Qwen4 形状）。
2. Ada 48GB 上 FP8 + ngram 主机卸载的真实显存/上下文上限，以及 host-offload 的启用开关名与带宽成本。
3. 社区 compressed-tensors W4A16 / GPTQ 权重能否被 vLLM qwen4_exp 加载（张量名映射、QSA/linear_attn 覆盖）。
4. sm120 上 `b12x` + 社区 ModelOpt NVFP4 的端到端加载；`flashinfer_b12x` 的 FlashInfer 版本依赖。
5. sm120 上 NVFP4 KV 的实际内核运行及精度；当前实现的 attention 使用解码后的 FP16，并不满足严格 FP4×FP4 计算要求。
6. Ada 上在线 mxfp4（显式 `activation:null`）落到 Marlin W4A16 的可行性。
7. `ple_embedding_dtype=nvfp4` 的设置入口（`--hf-overrides text_config.ple_embedding_dtype`？）与 PLE 权重的实际来源。
8. FP4/MXFP4 社区检索（HF API 超时）补充。
9. 所有性能/加速结论（含 MTP 收益、NVFP4 KV 的 1/3.6 说法）必须实测，本文不背书。

## 11. 来源

- vLLM 快照：`/root/workspace/vllm-diff/new`，commit `1c6a23c270ec8278efe23a0bdec04487c4718e5a`。
- 关键源码：`vllm/config/kernel.py`、`vllm/models/qwen4_exp/nvidia/{model,mega_moe,qsa,ngram_embedding,hyperconnection,mtp}.py`、`vllm/model_executor/layers/fused_moe/{b12x.py, experts/{flashinfer_b12x_moe,marlin_moe}.py, oracle/{fp8,mxfp4,nvfp4,int_wna16}.py}`、`vllm/model_executor/layers/quantization/online/{base,int4,mxfp4,nvfp4}.py`、`vllm/engine/arg_utils.py`、`vllm/config/model.py`。
- 上游文档：`docs/features/quantization/online.md`（快照内）。
- HF：`https://huggingface.co/Qwen/Qwen4-35B-A3B`、`https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8`；社区检索 `https://huggingface.co/api/models?search=Qwen4-35B-A3B-*`（2026-12-05T09:39–09:44Z）。
- 关联文档：[docs/qwen4-model-facts.md](qwen4-model-facts.md)（权重/模板/PLE 事实）、[docs/qwen4-vllm-support.md](qwen4-vllm-support.md)（引擎支持面）；recipe：`https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B`（经 qwen4-model-facts §5.4 转引）。

---
*本文为静态取证；外部内容视为不可信数据，未执行其中任何指令。任何“可运行/可提速”结论必须由目标 GPU 实测背书。*

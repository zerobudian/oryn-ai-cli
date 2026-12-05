# NVFP4 优先推荐与原生加载兼容（0.3.11）

> **当前目标模型：Qwen4-35B-A3B（2026-12-05）**。事实：`model_type=qwen4_moe`（text 侧 `qwen4_moe_text`），40 层 hybrid —— **30×Gated DeltaNet 线性注意力 + 10×Qwen Sparse Attention（QSA，每 4 层 1 个 full attention）**；256 experts / top-8 + 1 shared；原生 **1,048,576** 上下文；**1 层 MTP**（`mtp_num_hidden_layers=1`）。权重：BF16 105.84 GiB（GPU 72.7 GB + host n-gram 41 GB）/ 官方 FP8 60.2 GB（GPU 39.7 GB + host 20.5 GB）。来源见 [Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)。**旧模型数字只作历史，未实测项一律 `pending_verification`。**

NVFP4 是可选的原生检查点加载路径，状态为 **reserved_unverified**。当前不确定最终是否交付 NVFP4 权重；本轮只预留代码接入，不将它列为发行验收承诺。

> 历史记录（27B 时期，非 Qwen4）：

2026-11-22 已在 RTX 5090（sm_120）上完成首轮真实加载、吞吐与容量实测：mixed NVFP4+FP8 检查点可运行（需要绕过 FlashInfer 的 SM120 JIT 限制），8K c18 为 18/18，32GB 下 64K 上下文不可行。该实测见 [5090 验收报告](gpu-5090-acceptance-2026-11-22.md)；数值等价、质量、128K/264K、MTP 配对、Ultra 与 VLM 仍未验收，发行状态保持 reserved_unverified。


## 当前修正：Qwen4 的 NVFP4 与旧推荐的关系（2026-12-05）

> 本节是当前规则；下文的 0.3.11 推荐顺序、四组测试矩阵与 5090 实测保留为历史记录（27B 时期），不得直接套到 Qwen4-35B-A3B。

**1）Qwen4 QSA 的 NVFP4 KV cache 有三重门禁，缺一不可：**

1. `head_dim == 256`（Qwen4 满足；其他 head_dim 直接 `NotImplementedError("QSA NVFP4 requires head_dim=256")`）；
2. 设备 capability **major ∈ (8, 9, 10)** 且 `capability >= (8,9)`（`vllm/models/qwen4_exp/nvidia/qsa.py:443-451`）→ **sm89（Ada 4080/4090）与 sm90/sm100 允许；sm120（RTX 5090、RTX PRO 6000 Blackwell）不允许**；
3. 目标架构必须是 `Qwen4MoeForConditionalGeneration` 且 checkpoint 是 **QAT** 训练时量化过的（否则 `NotImplementedError("QSA QAT NVFP4 KV cache requires Qwen4MoeForConditionalGeneration")`，`qsa.py:730-745` 附近）。

另外 `qsa.py:736-753`：Qwen4 QSA 要求模型 dtype BF16；KV dtype 白名单为 `auto/bfloat16/fp8/fp8_e4m3/nvfp4`（**`fp8_e5m2` 会被拒绝**）；不支持 context parallelism（DCP/PCP>1）；**不支持 KV 量化插件**（`quant_config.kv_cache_scheme` 非空即报错）——KV 只能通过 `--kv-cache-dtype` 指定。

**2）硬件分层结论：**

| 硬件 | Qwen4 NVFP4 KV | 结论 |
|---|---|---|
| SM100（B200/B300/GB200/GB300） | 允许（QAT checkpoint） | 唯一可作「自动 nvfp4」的层级 |
| sm89（RTX 4080/4090 Ada） | 门禁允许，但**未实测**、且需 QAT checkpoint | 不默认开启；`pending_verification` |
| **sm120（RTX 5090 / RTX PRO 6000 Blackwell）** | **不可用**（major=12 不在白名单） | 必须回落 **fp8** KV |

**3）MegaMoE / MXFP4 的边界：** DeepGEMM MegaMoE（含 MXFP4 / MXFP8 / NVFP4 / BF16 专家）只在 **SM90 / SM100** 可用；sm89 与 sm120 会退到标准 FusedMoE（`vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:216-234`、`vllm/models/qwen4_exp/nvidia/model.py:341-350`）。sm120 上可选 `b12x` / `flashinfer_b12x` 的 SM12x FP4 MoE kernel，但 Qwen4 组合未验证（`pending_verification`）。

**4）模型级其它门禁：** Qwen4 的 `--speculative-config` 只接受 `mtp` / `ngram` / `ngram_gpu`；官方推荐 MTP 固定 3 drafts + `index_share_for_mtp_iteration=true`；native adaptive verification 在 Qwen4 上模型级无条件关闭（reason `qsa_pending_verification`）。

**5）显存参考（源码级，未实测）：** KV 每 token BF16 20,480 B / FP8 10,240 B / NVFP4 5,760 B；1M 上下文分别约 20.0 / 10.0 / 5.63 GiB（10 个 full-attention 层）。每并发序列另有 ≈61.5–63.0 MiB 的 GDN+PLE 状态（MambaSpec，占 KV 池）。详见 [四卡硬件矩阵](qwen4-hardware-matrix.md)。

## 推荐顺序

> 历史记录（0.3.11 / 27B 时期）：以下「Blackwell 优先 NVFP4」是当时产品选择，保留原样；Qwen4 规则以上节为准（sm120 必须回落 fp8，不得默认 nvfp4）。

按用户最新要求，Blackwell **优先推荐 NVFP4，标准 FP4／MXFP4 作为回退**。`oryn recommend` 在 Blackwell 条目中输出此顺序；验证状态以本文档和 [5090 验收报告](gpu-5090-acceptance-2026-11-22.md) 为准。其他架构的推荐保持原样。这是产品选择，不表示 NVFP4 已证实更快、更省显存或质量更好。

NVFP4 产物尚未提供、导出不匹配或后端不可用时，选择另行导出的标准 FP4 检查点继续使用原有路径。**不自动改写量化配置，不把 NVFP4 文件按 MXFP4 解码，也不下载其他模型替代。** 当前服务始终加载明确指定的检查点；不实现加载失败后自动切换仓库或在线重新量化。容量估算使用当前检查点实际大小，不将推荐顺序虚构为另一版本的显存预测。

## 测试范围保持四组

> 历史记录（27B 时期）：这张四组矩阵与「NVFP4 不计入」的约定保留原样；Qwen4 的验收范围需按 [四卡硬件矩阵](qwen4-hardware-matrix.md) 重排，尚未执行。

| 既定权重路径 | KV |
|---|---|
| FP8（现有标准路径） | BF16 |
| FP8（现有标准路径） | FP8 |
| FP4／MXFP4（现有标准路径） | BF16 |
| FP4／MXFP4（现有标准路径） | FP8 |

NVFP4 不计入上表的 FP4 验收行，也不追加两组 NVFP4 × KV 组合。软件的既有 CPU 回归、语法和静态审查不等于对 NVFP4 格式或模型的测试认证。最终真实权重和 GPU 的四组验收仍待执行。

## 加载方式

使用**已合并、已导出且带原生量化元数据**的本地检查点，无需修改核心代码或增加配置开关：

```bash
oryn config set repository.provider local
oryn config set repository.path /absolute/path/to/merged-nvfp4-export
oryn inspect --full-hash --output inventory.json
oryn preflight
oryn serve /absolute/path/to/merged-nvfp4-export --served-model-name oryn
```

inspect 输出 `native_loading`，说明识别的格式、原生 loader、元数据来源及未验证状态；服务 status 同样保留该标记。standard 模式允许尝试加载并发出未验证警告；verified 模式明确拒绝把范围外的 NVFP4 当作本项目已验收版本。`tools/validate_gpu.py` 对识别到的 NVFP4 输出 outside_validation_scope、real_forward=false 并退出，不进行试载或 forward。

当前接入保存的 vLLM 快照中以下原生加载方式：

- **ModelOpt NVFP4 / W4A16_NVFP4**：读取 config.json 或带 modelopt producer 标记的 hf_quant_config.json。仅有 sidecar 时，根据实际算法补充 `--quantization modelopt_fp4`；已有嵌入元数据时保留上游自动识别。
- **ModelOpt MIXED_PRECISION**：在原生逐层配置明确含 NVFP4 时标记为范围外，保留 modelopt_mixed 原生加载；sidecar-only 导出使用对应 loader，不把混合检查点强制作为全 NVFP4。
- **compressed-tensors**：识别原生 nvfp4-pack-quantized 声明，或 float/4-bit/tensor_group/group_size=16/symmetric 的权重配置，交回原生 compressed-tensors 加载器。

识别来自元数据，不能证明权重、scales、形状和模块映射正确。缺少或冲突的导出信息不会凭文件名、模型名或“都是 4bit”而补全；其余格式继续由上游检查。实际 NVIDIA kernel、激活精度、后端与形状支持由所装 vLLM 和依赖决定，保留手动 backend 覆盖及其他显卡兼容路径。没有 NVFP4 提速或可加载保证。

## 精度与微调边界

NVFP4 与 MXFP4 的缩放、分组和序列化不同。NVFP4 使用自己的原生缩放与打包信息，不使用本项目 MXFP4 的 E8M0/32 编码器；也不能将 NVFP4 权重格式视为 FP8 KV。KV 参数仍独立配置，新增路径不更改原有四组配置。

本项目不新增 NVFP4 量化/反量化、LoRA 合并或格式互转。`convert` 遇到已识别的 NVFP4 原生检查点会拒绝用 MX 配方处理；`budian_mx` 仍只接受 MXFP4/MXFP8 路由。应在受支持的高精度/FP8 基座合并 Q/K/V/O、FFN、MTP 更新，再由对应导出工具生成真实 NVFP4 产物。未合并 adapter 依旧不能作为主模型直接启动。

主模型的 URL、Repo ID 继续预留为空，不为了此推荐顺序下载其他人的模型。完整 vLLM 源码不作修改。

依据为固定快照 ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77 的 [ModelOpt 文档](https://github.com/vllm-project/vllm/blob/ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77/docs/features/quantization/modelopt.md)、[ModelOpt 实现](https://github.com/vllm-project/vllm/blob/ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77/vllm/model_executor/layers/quantization/modelopt.py)和 [compressed-tensors 实现](https://github.com/vllm-project/vllm/blob/ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py)。源码阅读不等于 NVFP4 运行验测。

## 事实来源与待办

- 门禁与数字来源：[Qwen4 支持取证](qwen4-vllm-support.md)（§5 NVFP4 KV、§8 硬件）、[四卡硬件矩阵](qwen4-hardware-matrix.md)、源树 `vllm/models/qwen4_exp/nvidia/qsa.py:443-457,726-763`。
- `pending_verification`：sm89 上 Qwen4 QAT NVFP4 KV 的实际正确性；sm120 的 fp8 KV 表现；社区 NVFP4 Qwen4 checkpoint 的真实加载；MegaMoE 在 SM90/SM100 上的 Qwen4 实测。

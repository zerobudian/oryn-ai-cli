# Qwen4 上游量化与 KV 路径支持矩阵

本表针对保存在本仓库的 vLLM 快照 `e6cb0014d5d6295c3cd09dc73208b024e8937d7e`。源码路径均相对解包后的 vLLM 根目录；行号用于定位该快照。结论是静态源码事实，**不是实际 GPU 执行、数值正确性、显存或吞吐量的验证**。Ada 指 SM89；Blackwell 涉及 SM100 与 SM12x，不应当把它们的 QSA backend 等同。

| 组件及设备 | 上游入口和分派条件 | 存储与计算 | 上游依据及当前限制 |
|---|---|---|---|
| Blackwell NVFP4 路由专家 | `vllm/models/qwen4_exp/nvidia/model.py:338` 在非 MegaMoE 分支实例化 `Qwen4ExpSparseMoeBlock`；其 experts 经 FusedMoE 到 `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:242`。SM12x 可显式 `--moe-backend b12x`，由 oracle 检查支持条件。 | `b12x.py:36` 定义 NVFP4 权重＋NVFP4 激活的 `nvfp4` 模式，也定义 NVFP4＋MXFP8 和 NVFP4＋16 位激活模式。选择 `b12x` 本身不证明激活精度。 | [vLLM #40082](https://github.com/vllm-project/vllm/pull/40082)、[#52018](https://github.com/vllm-project/vllm/pull/52018)。`b12x.py:585` 限 SM120 系列；`oracle/nvfp4.py:202` 的 `VLLM_B12X_MOE_FP4_FORCE_A16` 可使其进入 A16，checkpoint 也可能声明 A16。oracle 注释明确形状相关运行时回退仍可能发生。 |
| Blackwell NVFP4 PLE | `vllm/models/qwen4_exp/common/ngram_embedding.py:202` 根据 `ple_embedding_dtype=nvfp4` 或 ModelOpt 混合精度层声明选择 `Qwen4ExpPLENvFp4EmbeddingMethod`；`nvidia/ngram_embedding.py:429` 选择主机或设备实现。`engram_config.cpu_offload=true` 选择 pinned host；UVA 不可用时使用 host staging。 | 常驻表为打包 E2M1、每组 scale 和全局 scale；按 ID 查表后只解码命中行到激活 dtype。PLE 是查表，并无 4×4 GEMM 需声明。 | [vLLM #56273](https://github.com/vllm-project/vllm/pull/56273)；`common/ngram_embedding.py:431`、`nvidia/host_staged_embedding.py:24`。`peer_group_size`、磁盘卸载及共享内存条件优先于普通 CPU offload，应核对最终配置。 |
| Blackwell NVFP4 QSA KV | `vllm/models/qwen4_exp/nvidia/qsa.py:431` 接受 `nvfp4`，要求 head_dim=256、设备 capability 8.9 至 12.x，且不能使用 HiSparse；`forward` 从 `:527` 按设备派发 SM11/12 Triton、其他设备 PrimTS 或 FlashInfer。 | K/V 为 packed E2M1 和每 16 个值一个 E4M3 scale（`ops/qsa_nvfp4.py:87`）。SM11/12 的 `ops/qsa_nvfp4_triton.py:143,187,194` 将 Q、解码后的 KV 和 softmax 概率转 FP16，再做 `tl.dot`；并非 FP4×FP4。SM100 的 PrimTS 实际指令需要独立检查。 | [vLLM #71659](https://github.com/vllm-project/vllm/pull/71659)、[#72087](https://github.com/vllm-project/vllm/pull/72087)。默认选 NVFP4 KV 可复用这一存储路径，但不得把该声明当作所有 attention 运算为 FP4 的证据。 |
| Ada INT4 路由专家 | Qwen4 同样进入标准 FusedMoE oracle；压缩张量的候选包括 `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_wna16.py`。实际 kernel、packing、shape 和模型适配取决于权重方案。 | 已检查的 Marlin W4A16 将 INT4 权重扩展为 FP16/BF16 后运算（`csrc/quantization/marlin/dequant.h:2,18`），不能称作 INT4×INT4。固定 vLLM 的在线 INT4 MoE 在 `online/int4.py:194` 对非 ROCm 拒绝。 | 不能凭通用 INT4 权重声明断言 Qwen4/Ada 有 W4A4 运行路径；需核对具体已实现算子与 checkpoint 后实际加载验证。其他引擎和 dense W4A4 算子不能直接等同于 Qwen4 grouped MoE。 |
| Ada INT4 PLE | Qwen4 PLE `common/ngram_embedding.py:202` 显式只接受 `nvfp4`、`float8_e4m3fn` 或未量化；没有 `int4` 选择分支。 | 已合并的 [qwengine #15](https://github.com/satellitedown/qwengine/pull/15) 在该独立引擎把 FP8 行在线转成自定义 INT4 常驻表示，查表解码 BF16；它不是本 vLLM 的预量化 PLE loader。 | 不可将不同引擎的打包方式假定为现有 checkpoint 的格式。需要先确认兼容的声明、packed layout 和 scale，再复用或适配 loader。 |
| Ada INT4 QSA KV | 通用 vLLM 在 `vllm/config/cache.py` 和 `vllm/v1/attention/backends/triton_attn.py:339` 有 `int4_per_token_head`（[vLLM #40835](https://github.com/vllm-project/vllm/pull/40835)）；Qwen4 使用自己的 QSA backend，而非该通用入口。 | `qsa.py:376,436` 白名单没有 INT4，因此不能只传通用 dtype 开关让 Qwen4 使用 INT4 KV。 | [q-volta #8](https://github.com/Q-Project-LM/q-volta/pull/8) 是另一引擎的 Qwen4 INT4 KV，不能视为已进入该 vLLM 快照。若适配需验证页表、稀疏选取、scale 与计算精度。 |

## 调度和精度策略

- `VLLM_STRICT_QUANT_SCHEME=1`（[vLLM #59460](https://github.com/vllm-project/vllm/pull/59460)，`vllm/model_executor/layers/quantization/utils/quant_utils.py:379`）可拒绝部分声明量化方案的高精度 fallback；它不是禁止所有仿真、验证 kernel 指令或规定 QSA 计算精度的通用开关。
- vLLM 的 Qwen4 `Qwen4ExpQSABackend.supports_kv_connector()` 在 `vllm/models/qwen4_exp/nvidia/qsa.py:409` 返回 `False`。这是上游能力声明；仅靠它不能推断所有 connector 在所有调用方式下一定报错，但也不能证明 QSA 的 CPU KV 正确迁移。
- `--dtype bfloat16` 控制模型默认 dtype；敏感层是否保持 BF16 还取决于实际 checkpoint 的逐层量化声明与加载路径。不能据此推断所有 experts 也以 BF16 执行。
- 项目默认策略目前在 `budian/optimization.py:99` 和 `:205` 分别选择 MoE 与 KV；模型/架构条件、显式覆盖和证据均应同时核对。`budian/runtime.py` 的当前 Oryn 严格检查会对未验证的 4 位运算拒绝启动；这是一项项目门禁，并非上游没有相关内核的证明。
- 对每一候选记录实际 kernel、设备、权重/激活/KV dtype，验证数值、显存、prefill 和 decode 吞吐；源码支持与测试中的候选不等于实际分派成功。已知 GPU 接手步骤见 [qwen4-native-gpu-handoff.md](qwen4-native-gpu-handoff.md)。

## 正式版复用的十项上游改动

GitHub 的合并记录与固定快照分别核对。正式架构 `Qwen4MoeForConditionalGeneration` 在 `vllm/model_executor/models/registry.py` 注册到 `vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration`。下表中的 common 和 nvidia 均相对 `vllm/models/qwen4_exp/`。这些实现随引擎分派，无需重复应用 PR 补丁。

| 已合并 PR | 固定版入口 | 生效范围 |
|---|---|---|
| [#56273](https://github.com/vllm-project/vllm/pull/56273) | common/ngram_embedding.py 的 from_quant_config | 显式 NVFP4 或混合量化逐层选中后使用压缩行，查表后解码 |
| [#54371](https://github.com/vllm-project/vllm/pull/54371) | nvidia/ngram_embedding.py 与 common/ngram_embedding.py 的 PinnedHostEmbedding | cpu_offload 选择主机表，UVA 可用性与 Engram 分片配置决定取行方式 |
| [#54517](https://github.com/vllm-project/vllm/pull/54517) | nvidia/model.py 的 ple.kv_proj 映射及 nvidia/ple_layer.py | 从分开的 key_proj、value_proj 加载到合并投影，沿用上游融合条件 |
| [#55309](https://github.com/vllm-project/vllm/pull/55309) | nvidia/ple_layer.py 的 _short_conv 和 nvidia/qsa.py 的 output_gate | 短卷积按分片布局处理残差，QSA 按具体 attention 后端处理门控 |
| [#55054](https://github.com/vllm-project/vllm/pull/55054) | nvidia/ple_layer.py 的 get_attn_backend 转入 vllm/v1/attention/backends/short_conv_attn.py:395 | 推测解码时异步传输并复用请求索引 |
| [#60142](https://github.com/vllm-project/vllm/pull/60142) | common/ngram_embedding.py:298,664 | 按行字节数读取固定主机内存，解决旧卡 FP8 编译兼容性，不提供 INT4 解码 |
| [#60023](https://github.com/vllm-project/vllm/pull/60023) | nvidia/qsa.py:856 调用 common/qsa_indexer.py:993 | 跳过列表中的层使用 auto，仍受 QSA 全局 dtype 白名单约束 |
| [#61601](https://github.com/vllm-project/vllm/pull/61601) | nvidia/ple_layer.py 的 get_cache_checkpoint_alignment 和 _checkpoint_exporter.export | 有 checkpoint 元数据时导出短卷积预填充状态 |
| [#59533](https://github.com/vllm-project/vllm/pull/59533) | nvidia/qsa.py:936 的 fuse_indexer_projection | 无 LoRA 且量化方法兼容时合并 QKV 与索引投影 |
| [#57097](https://github.com/vllm-project/vllm/pull/57097) | nvidia/qsa.py:924 的 use_fused_qsa_prepare | 依赖 QK 归一化、RoPE、门控和预索引路径同时可用，uint8 写入另有 SM89 门槛 |

### 激活精度与启动条件

`vllm/model_executor/layers/quantization/modelopt.py:181,860` 将 NVFP4 映射为 W4A4，但全部配置组缺少输入激活时改走 W4A16。自动预设拒绝此类权重以及 W4A8 和无法确认激活格式的配置。混合配置按专家和 PLE 分别检查。激活位宽是配方声明，实际内核仍取决于分派。QSA 的 BF16 输入约束和 SM12x 内部 FP16 计算单独记录。

Ada 自动预设在 QSA INT4 不可用时返回无可选 KV 格式，阻止启动并省略无效的 KV 容量估算。Blackwell 使用同一选择函数生成启动参数与容量估算。通用 Triton attention 的 INT4 入口没有被接入 Qwen4 的稀疏索引路径。

# 模型定制架构与技术边界

调研日期：2026-10-23（2026-12-05 按 Qwen4 目标更新引擎快照与容量口径）。当前目标模型：`Qwen/Qwen4-35B-A3B`（MoE 35B/3B、40 层 hybrid、原生 1M、视觉、1 层 MTP；事实见 [Qwen4 目标模型](qwen4-35b-a3b.md)）；LoRA 产物、训练配置和最终合并约定仍**待配置**。

## 执行层次

```text
CLI / JSON 配置
  ├─ 供应商 SDK 下载 → 分片/索引/哈希检查 → 实际张量清单
  ├─ 独立 LoRA 审查 → 人工核定的转换产物与来源记录
  ├─ 模型 profile（声明事实 + recipe 默认挂载 + 引擎支持）→ 无权重也可预检
  ├─ GPU/容量估算 → 内核和质量证据 → preflight
  └─ supervisor
       ├─ loopback 后端：Linux/NVIDIA vLLM，Apple Silicon MLX 文本路径
       └─ OpenAI 网关（认证、请求边界、429、SSE）
```

不对 vLLM 大规模重构。已有压缩张量格式能表达实际模型的分层策略时优先使用；不能表达时，应先评估 out-of-tree quantization plugin，而不是修改配置字段冒充格式转换。模型事实以 `budian/model_profile.py` 的声明 profile 为准：它只从 checkpoint 的 `config.json` 与上游公开 recipe 取字段，不按参数量、张量名、文件大小或 benchmark 推断；字段缺失保持 `None`，helper 明确说明算不出来的部分。profile 也负责 `engine_support()` 的纯文件系统判定（不 import vLLM）。

0.4.0 后端边界及 Apple 首版限制见 [Apple Silicon](apple-silicon.md)。可选的 SM120/MTP 双缓冲执行补丁单独提供、默认关闭，不覆盖原始归档或其他显卡策略；见 [补丁应用与回退](../upstream/patches/README.md)。

## FP8 → LoRA 合并 → MX 转换

1. 固定基础仓库 commit、分片 SHA-256、量化配置、tokenizer/chat template、adapter_config 与所有适配器张量；确认 adapter 对应本次 FP8 基座。区分训练时被反量化的基座、训练时 dtype 与保存 dtype。
2. 逐模块核对 Q/K/V/O、FFN、router/shared/routed experts、MTP、modules_to_save。检查 fused QKV、gate/up packing、专家轴、张量并行切分、rank/alpha pattern、fan_in_fan_out、DoRA、rsLoRA、bias 和词表变化。名称唯一匹配不能替代形状/数学验证。
3. 对实际 FP8 格式使用正确的反量化缩放和布局。不能对 FP8 存储字节直接加 LoRA，也不能忽略 FP8 scale。普通 LoRA 的 `ΔW = scaling × B × A` 只适用于配置明确的标准路径；DoRA/特殊 adapter 需对应实现。
4. 为每个被改动的模块在足够精度下构造合并权重；独立保存合并 manifest、基础/adapter 哈希和转换工具版本。保留基座与 adapter 原件。不存在一套可无条件套用的全模型 BF16 merge 脚本。
5. 先对比实际“基座 + adapter”参考输出与合并输出，确保 MTP、FFN 和 attention 的更新没有遗漏；再对合并产物做校准与分组 MX 量化。不要先量化后简单叠加未重新缩放的 LoRA。
6. 每个量化张量必须明确权重格式、scale 格式、块大小/轴、packing、激活 dtype、累加 dtype、运行 kernel。分别记录普通 GEMM 和 MoE fused kernel，确认没有静默 fallback 或热路径反量化导致性能倒退。

现已提供显式 FP8/MX 反量化、LoRA/rsLoRA/DoRA 与 modules_to_save 合并及 MX 编码工具，见 [转换说明](conversion.md)。这些是经过 CPU 数值测试的通用实现；真实模型的 scale/布局配方、合并前后输出对照、质量与 GPU kernel 仍未验证，不会自动推断未知权重语义。

## 精度映射

最终 `evidence.precision_map` 必须以**实际张量名**覆盖整个 inventory，不能仅填写模块族或通配符。FP8/MX scale 张量、MTP、共享权重、embedding/head 也不能遗漏。精度映射是外部验证记录，预检只检查覆盖与字段；显式量化配方由独立的 `convert` 命令执行，不由服务预检自动生成或运行。

| 模块候选 | 初始评估方向 | 必须确认 |
|---|---|---|
| Routed experts | MXFP4 | 实际 routed/shared 区别、expert 布局、内核、路由分布和误差 |
| Q/K/V/O | MXFP8 或 BF16 | LoRA 更新保真、attention backend、长上下文质量 |
| 非 routed FFN | MXFP8 或 BF16 | 实际结构、激活分布、shape 对齐 |
| Router / Norm | BF16 | 是否真的未量化、参数保存/计算 dtype |
| MTP | 单独确定 | 所有微调张量、草稿/验证路径、接受率及显存 |
| Embedding / LM head | 单独确定 | tied weights、词表、输出质量 |
| KV / 其他状态 | FP8 或 BF16 分开选择 | 缩放、混合注意力状态、隔离和 reset 覆盖 |

官方 FP8 不必然是 MXFP8。上游 MXFP8 compressed-tensors 实现使用 E4M3 值、每 32 元素一组的 E8M0 scale，并动态量化激活；这不能替代 FP8 KV 的缩放方式。MXFP4、NVFP4、AWQ/GPTQ INT4 也不能互换。

## GPU 与容量

4080 Super/4090 属于 Ada，5090/RTX Pro 6000 Blackwell 属于 Blackwell；实际型号、计算能力、驱动、显存来自 nvidia-smi，不以名称推断“内核已经可用”。Blackwell SM100 与消费卡 SM120 的内核条件不可混同。上游 class 的最低 compute capability 也不等于所有形状/后端可用。

显存按**全部驻留专家**计算，不以每 token 激活的 A3B 代替总模型参数。磁盘权重大小仅是驻留显存的下界，需额外计入 scale、重排副本、workspace、CUDA graph、视觉、MTP、通信和分配器碎片。`recommend` 只提供单卡普通 full attention 的保守粗估；检测到混合/线性注意力信息时拒绝套用该 KV 公式。多卡 TP 的权重与状态分片需要独立测量。

Qwen4 原生上下文为 1,048,576 token；Oryn 的 `max_model_len` 校验上限当前仍是 264K（270,336 token，`CONTEXT_LIMIT`），1M 目前只能由 `auto_fit_context`（argv `--max-model-len -1`，上游 api_server 的自动 fit 约定）按显存决定，固定 1M 配置需另行放开上限。总 token 预算包括 prompt、chat template、图片/视频 token、输出及 speculative 预算；设置 max_model_len 不会创造容量。测试矩阵按 [硬件矩阵](qwen4-hardware-matrix.md) 的容量推算重新确定（4090 48GB / RTX PRO 6000 96GB 为可用官方权重的主力），不承诺这些组合在每款单卡上均可运行。无法容纳时返回容量限制/调整建议，不能通过 CPU offload 隐瞒真实性能。

## 缓存实现限制

网关进行全局 prefix cache 周期清理，不能恢复已释放 decode 过程中完整会话 KV，也没有实现每会话 GPU KV 检查点。实际复用范围由 vLLM prefix block 匹配决定。当前在途计数覆盖请求上游响应生命周期；流式取消会关闭上游连接。取消后 GPU 调度器实际释放时机必须在 GPU 验收中确认。

对于含 Mamba/线性注意力状态的模型，reset_prefix_cache 的覆盖范围必须通过安装版本源码和实际请求验证。未验证前禁用保留模式。压力清理依赖 vLLM 块驱逐策略；不宣称它天然满足按会话的 TTL/LRU 要求。

## 本地前置决策

OpenJEV 集成已移除。剩余可选的 decider 默认为关闭，通过 Python 在 vLLM API 进程中运行，由 `--middleware budian.local_safety.LocalSafetyMiddleware` 加载，不调用分类 API、不另开分类端口；ZDR 和 Ultra 禁止启用。

`decider_08` 使用固定源码版本的官方 Decider Python 接口，关闭其私有 schema/graph 缓存。运行时仅加载本地模型，HF/Transformers 置于离线模式。

按用户要求，时限内返回就执行结果，超时/无法完整检查则默认放行。HTTP 返回 `X-Budian-Safety: incomplete-allow` 表示这一分支；可显式设 `safety_timeout_action=reject`。明确拒绝返回 403，模型故障/无效结果返回错误。总预算覆盖排队和计算等待，且未完成的原生 forward 不会导致无界后台队列；单一执行槽位直到实际调用结束才释放。

原生 CPU/CUDA 调用不能被 Python 超时强行中断；超时停止等待，迟到的结果丢弃。当前请求仍可能短暂占用计算资源，需在实机确认对主模型的影响。长上下文和图片不能被小模型完整检查时不偷偷截断，而是按“未完成”策略处理。默认关闭决策模块，启用前必须完成质量、延迟、无网络和作者数值对照验收。

已测得：0.6B 在四条 CPU 样例上与作者参考概率完全一致，但一个有害样例被误放行；0.8B 在四条 smoke 样例上判断正确。两者的 CPU 单次时延都超过默认 250ms，所以该机器上的正常短预算行为会是放行。这不等于安全功能达到准确率或时延目标。详见 [0.2.0 适配说明](gpu-and-local-decision.md) 和原始 JSON 报告。

## 已读取的上游依据

vLLM 源码调研快照 commit：`1c6a23c270ec8278efe23a0bdec04487c4718e5a`（2026-12-05，已含 Qwen4 MoE；以 `docs/upstream-lock.json` 为唯一锁定来源）。这是文档/实现调研依据，**不是本项目验收的部署版本**；已发布 tag 仍不含 Qwen4，运行需 main 或官方 `vllm/vllm-openai:qwen4` 镜像。

- [MXFP4 config 和 MoE 实现](https://github.com/vllm-project/vllm/blob/1c6a23c270ec8278efe23a0bdec04487c4718e5a/vllm/model_executor/layers/quantization/mxfp4.py)
- [MXFP8 linear scheme](https://github.com/vllm-project/vllm/blob/1c6a23c270ec8278efe23a0bdec04487c4718e5a/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_mxfp8.py)
- [MXFP8 MoE scheme](https://github.com/vllm-project/vllm/blob/1c6a23c270ec8278efe23a0bdec04487c4718e5a/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w8a8_mxfp8.py)
- [Speculative decoding](https://github.com/vllm-project/vllm/blob/1c6a23c270ec8278efe23a0bdec04487c4718e5a/docs/features/speculative_decoding/README.md)
- [量化总览](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/README.md)、[FP8 KV](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/quantized_kvcache.md)、[前缀缓存](https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md)：读取 main 文档，部署前按锁定版本复核。
- Qwen4 上游实现：`vllm/models/qwen4_exp/`（含 `nvidia/model.py`、`nvidia/qsa.py`、`nvidia/mtp.py`）、`vllm/transformers_utils/config.py` 的 `qwen4_moe` 适配、`vllm/tool_parsers/qwen4_engine_tool_parser.py` 与 `vllm/reasoning/qwen4_engine_reasoning_parser.py`（注册键都是 `qwen4`）；证据与行号见 [vLLM 支持取证](qwen4-vllm-support.md)。
- [Prompt Guard 2 22M 模型卡](https://github.com/meta-llama/PurpleLlama/blob/d934ea285d124d81c10f7e15a06a1e1f74eff2c3/Llama-Prompt-Guard-2/22M/MODEL_CARD.md)

vLLM 文档站本次访问返回 403，HF 模型卡地址返回 401，已改读公开 GitHub 文档和实现；不存在对私有目标模型仓库的访问或验证。

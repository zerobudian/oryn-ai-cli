# MTP 自适应验证与自动选择

启用 MTP 后，**支持 AV 的模型族**默认使用 vLLM 原生 Adaptive Verification（AV）。它根据草稿置信度、在线接受/拒绝反馈与启动时实测的成本曲线，选择每步、每请求需要验证的草稿前缀。`mtp_draft_tokens` 是上限，不是每轮必须验证的长度。**Qwen4 是族级例外：默认固定深度，不参与 AV**（原因 `qsa_pending_verification`，见下文）。

本项目接入配置、预检、服务环境、状态与验收工具；不重写验证器、在线估计器或 CUDA kernel，不人为提高接受概率，不使用 synthetic acceptance 或有损 relaxed acceptance。该机制与只按 batch size 查表调整 K 不同，也不是把普通 MTP 更名为 DSpark。

## 默认与使用

- `mtp_enabled=null`：默认自动选择。当前白名单为源码已核对的 **Qwen3.5 / Qwen3-Next / Qwen4** 族，检查明确的 MTP 层数（Qwen4 用 `mtp_num_hidden_layers`，回退 `mtp.num_hidden_layers`）、未合并 adapter、fc/norm/逐层 attention 与 MLP 权重组，以及已安装 vLLM 的通用 AV 和对应模型加载器。Qwen4 的加载器是 `vllm.models.qwen4_exp` 包里的 `Qwen4ExpMTP`（不是 `model_executor/models/qwen4_moe.py`），探测器按 registry 的模块串解析包/文件，并要求同时存在 `Qwen4MoeForConditionalGeneration` 别名——旧快照只有实验包时会被正确判为不支持。条件不满足时关闭并报告原因。结构检查不能证明权重完整性、微调效果、输出质量或提速，真实模型仍需单独验收。
- `mtp_enabled=false`：显式关闭；历史配置中保存的 false 保持不变。`true` 显式开启并由 vLLM 执行实际加载检查。其他模型类型不会因为名字相似而自动启用，可按真实权重和框架支持手动选择。
- `mtp_adaptive_verification=true`：开启 MTP 时默认 AV，旧配置缺少此字段时同样采用新默认。
- `mtp_draft_tokens=null`：null 采用声明 profile 的默认（Qwen4 官方 recipe 为 **3**；其他模型回退 1）；显式值范围 1..8。是上限，不能把 4 或 8 当成最佳值。
- `mtp_index_share=null`：null 采用声明 profile 的默认（Qwen4 recipe 为 **true**）；仅 Qwen4 族写入 `speculative_config.index_share_for_mtp_iteration`。
- `mtp_profile_context_len=null`：优先使用合法的继承环境配置，否则取 `min(8192, max_model_len)`。显式配置可覆盖继承值，范围为 1..max_model_len。长上下文需选择有代表性的成本采样长度，并评估预热显存与时长；不自动按 128K 做重型预热。

```bash
# 已合并并确认含可用 MTP 权重的模型；4 只是示例上限
oryn serve /path/to/model --enable-mtp --mtp-draft-tokens 4
# 无 GPU 加载即可查看配置计划、自动选择原因和所装源码支持情况
oryn mtp-plan
# 让旧配置恢复自动选择
oryn config set mtp_enabled null
# 保留原固定长度路径，也可兼容不支持 AV 的上游/后端
oryn serve /path/to/model --enable-mtp --no-enable-adaptive-verification
# 设置成本采样的 KV 上下文（示例值，不能代替调优）
oryn config set mtp_profile_context_len 16384
```

服务与离线 GPU smoke 共用 `budian.speculation.plan`。对支持 AV 的模型族，传入 `method=mtp`、最大草稿长度、`enable_adaptive_verification=true` 和 `compilation_config.cudagraph_mode=FULL_AND_PIECEWISE`，新上游已强制 Model Runner V2，Oryn 不再向子进程写 `VLLM_USE_V2_MODEL_RUNNER`（显式 `0` 仍视为禁用覆盖）；子进程仅带成本采样上下文。对 Qwen4 族，只传固定深度 `mtp` 计划（默认 `num_speculative_tokens=3`、`index_share_for_mtp_iteration=true`），结果里 `adaptive_disabled=qsa_pending_verification`，不写 `enable_adaptive_verification`。健康状态中的 mtp_plan 表示传入的配置，不是 kernel 执行证明。

## Qwen4 族规则（新增）

- 已核实：Qwen4 的 MTP 本体在 vLLM 通用 AV 支持范围内，但 QSA 只声明 `AttentionCGSupport.UNIFORM_BATCH`、没有编译期可变长 decode 的 CUDA Graph 覆盖，官方 recipe 也未启用 AV；**组合是否可开启 = `pending_verification`**（证据 [vLLM 支持取证](qwen4-vllm-support.md) §2.4）。
- Oryn 的实现：`budian/speculation.py:13-16` 定义 `QWEN4_ADAPTIVE_REASON='qsa_pending_verification'`；`plan()` 对 `qwen4_moe`/`qwen4_moe_text` 在生成固定深度计划后直接返回 `adaptive_disabled`，**即使 `mtp_adaptive_verification=true` 也不会打开 AV，也不会因此报错拒绝**。这是族级默认，不是对用户配置的静默改写。
- 权重/引擎门槛仍然生效：声明层数、MTP 权重组前缀、已装引擎的加载器与别名缺一不可；任一不满足时 `mtp_enabled=null` 的选择结果是 disabled + 明确 reason，`oryn mtp-plan` 可见。
- 将来实机验证通过后，才考虑把该族加入 AV；在此之前不要用旧目标的接受率或收益数字外推。

## 兼容与错误边界

预检兼容 wheel 和 editable 源码安装，在不导入 CUDA 的情况下检查已装 vLLM 源码是否包含通用 MTP 所需 AV 标志、在线接受率估计器接线及管理器；只有旧 DSpark 标志不足以通过。该检查不是完整运行兼容性保证。

- AV 需要 Model Runner V2 和完整的变长 decode CUDA Graph/注意力后端支持。明确的 `VLLM_USE_V2_MODEL_RUNNER=0` 或 `enforce_eager=true` 会给出错误及关闭 AV 的办法；不覆盖用户的明确禁用，不静默改成固定验证。
- 上游仍负责实际 backend、shape、MTP 架构、dtype 与显存检查；不满足时启动失败。不能由 SM89/SM120 的型号推断 AV 一定可用；本轮未修改这些显卡或其他架构的 kernel 策略。
- 上游不支持 AV 与运行时 LoRA 挂载/流水线并行的组合。项目原本要求独立合并的检查点，已合并的 LoRA 权重与动态挂载不是同一种情况。仍需验证私有 MTP 微调与 MX 精度组合。
- 不改变主模型采样温度、top-p 或标准拒绝采样；数学上的分布保持不等于逐 token/逐 seed 字节一致，也不替代量化质量验证。
- 未完成任何主模型、GPU、1M、MTP 收益或成本预热实测。不将 DeepSeek 的测量结果、旧目标 27B 的 MTP 报告或上游 recipe 默认值套用为 Qwen4 的实测结论。

## 验测与审计

配置回归覆盖新默认、手动关闭、旧配置迁移、非法类型、eager/V2 冲突、profile 边界、服务与离线参数一致、预检证据绑定、CLI 参数保存。CPU 模拟后端的真实子进程测试还确认了参数和环境变量实际传递及状态可查询；它不执行 MTP。

自动探测复用 safetensors 结构校验，但不为每次探测重复哈希 tokenizer 等文件；正式预检和证据绑定仍执行原有指纹计算。可用 `python tools/benchmark_mtp_metadata.py --output /tmp/mtp-metadata.json` 复测。一次 8MiB 合成 tokenizer 的 CPU 热缓存对照见 [原始数据](audit-redesign/mtp-metadata.json)：中位数分别约 10.4ms 和 0.18ms；这是本机文件扫描开销，不是 GPU 推理收益。

`tools/validate_adaptive_cpu.py` 从指定上游源码 AST 提取未修改的 CPU 可执行数学函数，使用合成输入执行置信度分配、零预算、CUDA Graph padding 成本表和成本驱动预算选择；不导入完整 vLLM/CUDA，不运行在线 Triton 估计器。在合成成本下，低验证成本选择 4 个总 token，高成本选择 1 个；这些数字是逻辑断言，不是速度测量。

使用 `tools/audit.py --upstream /path/to/pinned/vllm ...` 会执行上述额外检查并保存原始结果。严格验收模式新增 AV kernel、质量与 benchmark 证据项，环境签名包含完整 MTP 计划和相关环境，旧固定长度凭证不能直接覆盖新的 AV 配置。standard 模式仍允许缺少质量证据，但标明未验证。

本轮原始结果和人工处置见 [0.3.7 审计](review-0.3.7.md)。

## 依据

- [DeepSeek DSpark 论文](https://arxiv.org/abs/2607.05147)：置信度与负载相关的验证预算。
- [vLLM：无置信度头的在线估计器](https://vllm-project.github.io/2026/10/14/adaptive-verification-online-estimator.html)：将 AV 扩展到普通 MTP 等草稿方法。
- [固定源码的 AV 文档](https://github.com/vllm-project/vllm/blob/1c6a23c270ec8278efe23a0bdec04487c4718e5a/docs/features/speculative_decoding/adaptive_verification.md)与[实现](https://github.com/vllm-project/vllm/blob/1c6a23c270ec8278efe23a0bdec04487c4718e5a/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py)。部分旧 docstring 仍写 DSpark only，实际通用 speculator 与更新文档已接入在线估计器；因此同时核查代码而非仅信字段名。

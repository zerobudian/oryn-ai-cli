# MTP 自适应验证（0.3.7）

启用 MTP 后默认使用 vLLM 原生 Adaptive Verification（AV）。它根据草稿置信度、在线接受/拒绝反馈与启动时实测的成本曲线，选择每步、每请求需要验证的草稿前缀。`mtp_draft_tokens` 是上限，不是每轮必须验证的长度。

本项目接入配置、预检、服务环境、状态与验收工具；不重写验证器、在线估计器或 CUDA kernel，不人为提高接受概率，不使用 synthetic acceptance 或有损 relaxed acceptance。该机制与只按 batch size 查表调整 K 不同，也不是把普通 MTP 更名为 DSpark。

## 默认与使用

- `mtp_enabled=false`：模型训练/权重未就绪，不自动启用未知的 MTP；非 MTP 服务路径保持原样。
- `mtp_adaptive_verification=true`：开启 MTP 时默认 AV，旧配置缺少此字段时同样采用新默认。
- `mtp_draft_tokens=1`：保留既有上限。上限为 1 时只能在零/一个草稿预算间选择；想使用更长前缀，应按真实 MTP 支持与测试手动调整，不能把 4 或 8 当成最佳值。
- `mtp_profile_context_len=null`：优先使用合法的继承环境配置，否则取 `min(8192, max_model_len)`。显式配置可覆盖继承值，范围为 1..max_model_len。长上下文需选择有代表性的成本采样长度，并评估预热显存与时长；不自动按 128K 做重型预热。

```bash
# 已合并并确认含可用 MTP 权重的模型；4 只是示例上限
oryn serve /path/to/model --enable-mtp --mtp-draft-tokens 4
# 无 GPU 加载即可查看配置计划、所装源码支持情况
oryn mtp-plan
# 保留原固定长度路径，也可兼容不支持 AV 的上游/后端
oryn serve /path/to/model --enable-mtp --no-enable-adaptive-verification
# 设置成本采样的 KV 上下文（示例值，不能代替调优）
oryn config set mtp_profile_context_len 16384
```

服务与离线 GPU smoke 共用 `budian.speculation.plan`，传入 `method=mtp`、最大草稿长度、`enable_adaptive_verification=true` 和 `compilation_config.cudagraph_mode=FULL_AND_PIECEWISE`；仅在子进程设置 `VLLM_USE_V2_MODEL_RUNNER=1` 与成本采样上下文。健康状态中的 mtp_plan 表示传入的配置，不是 kernel 执行证明。

## 兼容与错误边界

预检兼容 wheel 和 editable 源码安装，在不导入 CUDA 的情况下检查已装 vLLM 源码是否包含通用 MTP 所需 AV 标志、在线接受率估计器接线及管理器；只有旧 DSpark 标志不足以通过。该检查不是完整运行兼容性保证。

- AV 需要 Model Runner V2 和完整的变长 decode CUDA Graph/注意力后端支持。明确的 `VLLM_USE_V2_MODEL_RUNNER=0` 或 `enforce_eager=true` 会给出错误及关闭 AV 的办法；不覆盖用户的明确禁用，不静默改成固定验证。
- 上游仍负责实际 backend、shape、MTP 架构、dtype 与显存检查；不满足时启动失败。不能由 SM89/SM120 的型号推断 AV 一定可用；本轮未修改这些显卡或其他架构的 kernel 策略。
- 上游不支持 AV 与运行时 LoRA 挂载/流水线并行的组合。项目原本要求独立合并的检查点，已合并的 LoRA 权重与动态挂载不是同一种情况。仍需验证私有 MTP 微调与 MX 精度组合。
- 不改变主模型采样温度、top-p 或标准拒绝采样；数学上的分布保持不等于逐 token/逐 seed 字节一致，也不替代量化质量验证。
- 未完成任何主模型、GPU、128K、MTP 收益或成本预热实测。不将 DeepSeek 的测量结果套用到 Qwen 或消费卡。

## 验测与审计

配置回归覆盖新默认、手动关闭、旧配置迁移、非法类型、eager/V2 冲突、profile 边界、服务与离线参数一致、预检证据绑定、CLI 参数保存。CPU 模拟后端的真实子进程测试还确认了参数和环境变量实际传递及状态可查询；它不执行 MTP。

`tools/validate_adaptive_cpu.py` 从指定上游源码 AST 提取未修改的 CPU 可执行数学函数，使用合成输入执行置信度分配、零预算、CUDA Graph padding 成本表和成本驱动预算选择；不导入完整 vLLM/CUDA，不运行在线 Triton 估计器。在合成成本下，低验证成本选择 4 个总 token，高成本选择 1 个；这些数字是逻辑断言，不是速度测量。

使用 `tools/audit.py --upstream /path/to/pinned/vllm ...` 会执行上述额外检查并保存原始结果。严格验收模式新增 AV kernel、质量与 benchmark 证据项，环境签名包含完整 MTP 计划和相关环境，旧固定长度凭证不能直接覆盖新的 AV 配置。standard 模式仍允许缺少质量证据，但标明未验证。

本轮原始结果和人工处置见 [0.3.7 审计](review-0.3.7.md)。

## 依据

- [DeepSeek DSpark 论文](https://arxiv.org/abs/2607.05147)：置信度与负载相关的验证预算。
- [vLLM：无置信度头的在线估计器](https://vllm-project.github.io/2026/10/14/adaptive-verification-online-estimator.html)：将 AV 扩展到普通 MTP 等草稿方法。
- [固定源码的 AV 文档](https://github.com/vllm-project/vllm/blob/ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77/docs/features/speculative_decoding/adaptive_verification.md)与[实现](https://github.com/vllm-project/vllm/blob/ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py)。部分旧 docstring 仍写 DSpark only，实际通用 speculator 与更新文档已接入在线估计器；因此同时核查代码而非仅信字段名。

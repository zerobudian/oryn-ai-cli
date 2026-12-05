# 0.3.2 当前环境代码审查

日期：2026-10-24。审查基线：0.3.1 / e1ebe2fde2257a46a56d336dea5bad04d0d42d15。

结论：发现并修复两项专项选择路径的兼容性缺口。当前交付属于架构适配和未验证调优，**没有已证明的性能提升，也没有完成原始需求的全部验收**。本报告是开发者自审，不是第三方独立审计。

## 范围与方法

人工对照 Budian 的 rtx_policy、rtx_kernels、rtx_vllm_linear、optimization、vllm_quant、worker 与固定 vLLM 快照的 ModelOpt/MXFP4 生命周期、融合输入契约、kernel 优先级及 IPC 权重缓存。抽查 runtime/config/hardware/local_safety 的预检、KV dtype、时限与缓存边界，并运行整个 CPU 回归套件和静态扫描。这不是逐条证明全部业务需求的形式化验证。

上游快照：ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77（历史：ecd1e125 时期；当前锁定已升级至 `1c6a23c270ec8278efe23a0bdec04487c4718e5a`）。当前环境没有 nvidia-smi、nvcc 或可运行的 CUDA/vLLM。数值测试使用既有隔离 CPU PyTorch 环境，未加载私有主模型。

## 已修复发现

| 编号 | 问题及触发条件 | 影响与处理 |
|---|---|---|
| R1 | ModelOpt 基类在 create_weights 暴露原 kernel 的 `_input_quant_key`；随后专项分支换成 b12x/Marlin 等返回 None key 的 kernel。上游 expose_input_quant_key 只写非 None，不清旧值 | 融合上游可能继续输出 QuantizedActivation，而新 kernel 要求普通 Tensor。替换 kernel 时先删除旧标记，再暴露新契约；选择失败或 BMM 路径不改原契约。新增回归覆盖 key→None、key→新 key、fallback/BMM |
| R2 | MXFP4 的本地 BF16 variant 或 MXFP8 的本地优先级可改变权重打包布局；上游 WeightCacheKey 不包含 Budian 本地选择策略/相关环境标记 | 不能保证 daemon 与 engine 的预处理布局相同。专项 MXFP4 实例和 MXFP8 方法明确声明 supports_pre_processed_weights=False，让上游 IPC 支持检查拒绝该组合。尚未实现带专项 backend 指纹的 IPC 权重复用；关闭专项选择可使用原上游路径 |

R1 是可能引发运行失败的输入契约缺陷；R2 是跨进程布局不一致风险，当前环境未实际复现 GPU 数据误用。不要将拒绝不安全组合写成“已完整实现权重缓存”。这里指模型预处理权重缓存，**不是请求 KV Cache**。

新增回归曾对修复前的源码执行：R1 测试失败，R2 测试报告缺失保护属性；两项均成功暴露原缺口。原始预期失败记录在 audit-0.3.2/regression-before.txt。修复后完整套件 84 项通过，没有跳过。kernel 和方法生命周期测试仍使用合成依赖，不是原生 CUDA 调用。

## 性能与兼容性判断

- Ada 的 Marlin 可能已是上游自动选择结果。没有理由仅凭再指定一次就宣称加速。
- SM120 的 b12x 优先级不同于上游 MXFP8 列表；代码可以改变选择，但未证明在目标形状、并发和长上下文下更快。W4A16 也不等于 FP4×FP4 原生算术。
- 显存批次表和较少 CUDA Graph 捕获形状是启发式候选。它们可能减少启动/图内存，也可能增加 padding 或削弱 prefill 吞吐。架构文档不提供这些参数的端到端最优性证明。
- 保留可关闭专项策略的开关及显式参数覆盖。不会把 OOM/RuntimeError 吞成“回退成功”。不在逐 token 路径加入 Python 选择逻辑。
- 18 组取自 0.3.0 的非目标架构完整结果、调优矩阵和启动参数快照仍相同。重新逐文件比较上游 tar：8,410 个原始文件无修改或缺失。它们证明保留了源码和所覆盖的控制面行为，不能证明所有显卡都已运行验收。

## 本轮验证

| 检查 | 结果 | 原始记录 |
|---|---|---|
| 完整 CPU 测试 | 84 项通过，0 跳过 | audit-0.3.2/tests.txt |
| Ruff F/E9、Python 字节码编译 | 通过 | audit-0.3.2/summary.json、ruff.json |
| Bandit | 8 LOW、2 MEDIUM、0 HIGH | audit-0.3.2/bandit.json |
| 固定 vLLM 源码接口对照 | 所列 9 项通过 | audit-0.3.2/summary.json |
| 完整上游原始文件完整性 | 8,410 文件未改变 | audit-0.3.2/vllm-integrity.json |

Bandit 的 subprocess/PATH 告警与本地 from_pretrained 告警没有隐藏；沿用 audit.md 的逐类人工处置。无 HIGH 不等于不存在漏洞；AST 接口对照也不等于原生模块可导入或 forward 成功。

## 未完成与后续验证

1. 私有基础权重、LoRA 配置/适配器及最终合并方式仍待配置；尚无该模型的最终逐模块精度表、语义合并验收或专属转换 recipe。
2. 硬件推荐器仅估算普通完整 attention、单 GPU 未分片 KV；没有实现完整的混合状态缓存/自动精度并发优化器。
3. 视觉、MTP 是配置与加载入口，尚无用户实际权重的正确加载、输出质量、128K 稳定性或 decode 收益证明。
4. KV 留存是全局周期排空/清理，不是完整会话状态快照。ZDR 是应用层不持久化，不提供物理显存擦除保证。Responses 是已声明的无状态子集。
5. 前置决策超时/未完成默认放行的原有行为保持；模型故障仍报错。公开模型的历史误判和超过默认 CPU 时限的问题仍然存在。
6. 后续真实性能应在相同权重、tokenizer、上下文、并发、KV/MTP 与质量标准下比较原生 vLLM、关闭专项策略、开启专项策略，记录 TTFT/TPOT/吞吐/显存；没有测量前不填性能数字。

本轮没有修改其他架构的优化策略，也没有用代码审查代替上述验收。

# RTX Blackwell SM120 架构适配与待验证调优

**当前目标：Ada 使用实际 AWQ/GPTQ INT4 检查点，Blackwell 使用实际 FP4 检查点。** Ada 自动策略只有在配置明确声明 AWQ/GPTQ bits=4 时才进入相应调度候选，否则回退 portable；原生 kernel 仍由 vLLM 按实际设备、格式和形状选择。RTX 5090、RTX PRO 5000/6000 Blackwell 按实际 SM120 与显存检测。此前 0.3.9“放弃 Ada”的表述已由用户后续要求取代。

0.3.2 审查修复见 [审查报告](review-0.3.2.md)。本页候选策略不是已证明的性能提升。专项路径暂不支持上游 IPC 预处理权重缓存：本地 kernel 选择没有进入其缓存指纹，不能保证打包布局相同，因此明确拒绝该组合。需要上游原有缓存行为时，使用 `BUDIAN_RTX_OPTIMIZATION=off` 关闭专项选择；不能将不同 backend 的缓存直接互换。

## 范围

按用户确认，“两个”指两种架构。SM89 覆盖 RTX 4080、4090 及双倍显存改装版；SM120 覆盖 5090、RTX Pro 5000/6000 Blackwell。运行时读取真实 compute capability 和显存，不按商品名称推断显存，也不把改装版当作多出 Tensor Core/L2/带宽。

SM120 专项 kernel 候选仍有独立门禁；Ada INT4 沿用上游真实分发，不假定 Marlin 一定可用。另有[默认关闭的 AWQ 分块加载实验](../upstream/patches/README.md)，不改变 kernel 或其他架构路径，且尚未在 GPU 验证。SM100/101/103、SM121、Hopper、Ampere、其他 NVIDIA、ROCm、CPU 及混合架构原有策略均保留。完整 vLLM 原始归档不修改、不裁剪，不全局重排 kernel registry，不设置影响其他平台的全局强制 backend。

## 官方文档依据

已实际下载阅读官方页面，URL、时间、内容 SHA256 和失败 URL 记录在 nvidia-architecture-sources.json。以下是架构事实，不是本项目吞吐测量。

| NVIDIA 文档 | 关键事实 | 本项目对应实现 |
|---|---|---|
| [Ada Tuning Guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html) §1.4.1/1.4.2 | SM89：48 active warps/SM、64K 32-bit registers/SM、100KB shared/SM、99KB shared/block；第四代 Tensor Core 支持 FP8 | Ada MX 打包权重优先 Marlin W4A16/W8A16；不假设原生 block-scaled FP4 MMA；shape/设备限制交由真实 kernel 检查 |
| [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) §1.4.1.1 | SM120：48 active warps、128KB shared/SM、99KB shared/block；不同于 SM100 的 64 warps/228KB shared | SM120 单独选择专用候选，不应用 B200 的大 shared-memory tile 假设 |
| [CUTLASS Blackwell Functionality](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms) SM120 section | SM120 窄精度使用 mma.sync block-scale 指令；该系列 GEMM 为 TN layout，GeForce cluster 1×1×1，区别于 SM100 tcgen05/2SM 路径 | 优先 SM120 b12x / FlashInfer CUTLASS 候选，保留上游权重 scale swizzle；不强行复用 SM100 CuTe-DSL/DeepGEMM 候选 |
| [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus) | 4080/4090 为 8.9；5090、RTX Pro 5000/6000 Blackwell 为 12.0 | 精确 cap gate，不由“Pro”“6000”或“S”推断架构 |
| [Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html) | cubin/架构专属特性/PTX 的兼容性不同 | 保留完整多架构构建；以现有 vLLM CMake/NVCC 支持的 8.9、12.0a/12.0f 等生成，不能把一个专属 cubin 当作所有架构通用 |

Ada 的 98MB L2 是 AD102 最大实例，不套用到全部 Ada 芯片；新策略没有按这一最大值分配持久 L2。NVIDIA 对硬件指令的理论吞吐描述不等于模型端到端加速比例。

## 实际代码变化

### 打包权重的执行路径

仅 budian_mx 检查点的自动 backend 使用本地选择器。下列 MXFP8 内容是保留的历史兼容路径，当前目标模型不再规划 FP8 权重版本；FP8 KV 仍独立支持。

- 历史 Ada 设计保留 Marlin 候选列表，当前运行期不进入本项目选择器；实际计算由上游负责。
- SM120 MXFP4 MoE：依次探测 b12x BF16-activation、FlashInfer CUTLASS BF16-activation、Marlin；这些候选均须通过实际 `is_supported_config`。默认不降低 activation 精度。W4A16 路径不声称每个 kernel 都直接使用原生 FP4 MMA；实际算术由所选实现决定。
- SM120 MXFP8 linear：优先 b12x，再 FlashInfer CUTLASS，再 Marlin。前两者可使用 SM120 原生 block-scaled GEMM；实际依赖、N/K 对齐、dtype 等须通过 `is_supported` / `can_implement`。
- linear 在 create_weights 后、加载/重排前选择 kernel，随后沿用该 kernel 的上游打包与 swizzle 生命周期；注册 loader-v2，类可被 worker 导入/序列化。
- MoE 先用完整 config/shape 检查候选，再复制配置选择 alias；仅在分配权重前将候选固定为已核验的 BF16 variant。原 config 不修改，也不全局切换环境变量强制 A16。
- 可选依赖缺失/shape 不支持时保留原选择器。用户指定 backend、禁用 kernel、batch-invariant 模式、实时 expert LoRA 均不被本地自动规则覆盖；CUDA RuntimeError/OOM 不被吞作“换个 backend 就成功”。

选中方法的 `budian_architecture_selection` 属性保存架构、候选、精度及失败候选原因，不含请求内容。选择器只在加载阶段运行，不给每个 decode token 加 Python 分支。

### 批次和 CUDA Graph

按每个参与设备检测到的最小显存容量设置候选 budget。下列是可覆盖的启发式起点，不是 NVIDIA 官方最优参数或已验证吞吐：

| 实测单卡容量 | Ada token batch 起点 | SM120 token batch 起点 |
|---|---:|---:|
| ≤20GiB | 2048 | 4096 |
| 24–32GiB | 4096 | 4096 |
| 48–72GiB | 8192 | 8192 |
| ≥80GiB | 8192 | 16384 |

因此相同 GPU 名称的 16→32GB 或 24→48GB 改装版会按真实容量选择不同起点。≥64K 上下文且并发≥16 时将 activation budget 限为 Ada 2048 / SM120 4096，给 KV/状态留空间；这不证明模型一定装得下。

CUDA Graph 只覆盖当前 max_num_seqs 所需的 1/2/4/8…及末档 batch；MTP 时乘以实际配置的 draft_tokens+1。减少未请求的大图形状；不关闭上游 graph 调度。enforce_eager 时不下发 graph sizes；显式 token batch 和 graph size 优先。

## 开关和手动覆盖

```bash
# 当前默认只对实际 SM120 启用本项目 Kernel 选择分支
budian serve /model --max-num-seqs 8
# 停用本次新增策略，恢复该卡 0.3.0 的调度与原 kernel 选择
budian serve /model --no-rtx-architecture-optimization
# 用户自定参数
budian serve /model --max-num-batched-tokens 4096 --cudagraph-capture-sizes 1 2 4 8
# 保留原 portable 路径
budian serve /model --performance-profile portable
```

配置字段 rtx_architecture_optimization / cudagraph_capture_sizes 同样可通过 config set 管理。直接使用 vLLM CLI 加载 Budian 插件时，`BUDIAN_RTX_OPTIMIZATION=off` 可关闭本地 kernel 优先级。直接 vLLM 的多卡 cohort 未知时不猜测同构；Budian supervisor 核对同构后才传入 cohort 标记。

## 审计和验证

新增测试检查改装显存、长上下文/MTP 图尺寸、显式覆盖、unsupported fallback、BF16 activation 保持和 CUDA 错误传播。18 组非目标设备基线取自 v0.3.0，逐项比较 resolve 完整结果、tuning_grid 和真实启动 argv，确保其他卡行为保持原样。

静态扫描、CPU 控制流与原 vLLM 源码接口对照见 audit-0.3.1。选择器测试的 kernel 是合成契约；本轮按既定范围完成编码和审计，没有运行目标 GPU、不声称实测加速，也没有用删除其他架构来实现所谓优化。

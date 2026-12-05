# AutoDL 5090 部署优化与审查（0.3.12）

> **当前目标模型：Qwen4-35B-A3B（2026-12-05）**。事实：`model_type=qwen4_moe`（text 侧 `qwen4_moe_text`），40 层 hybrid —— **30×Gated DeltaNet 线性注意力 + 10×Qwen Sparse Attention（QSA）**；256 experts / top-8 + 1 shared；原生 **1,048,576** 上下文；**1 层 MTP**（官方推荐 3 drafts + `index_share_for_mtp_iteration=true`）。权重：BF16 105.84 GiB（GPU 72.7 GB + host n-gram 41 GB）/ 官方 FP8 60.2 GB（GPU 39.7 GB + host 20.5 GB）。来源见 [Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)。**旧模型数字只作历史，未实测项一律 `pending_verification`。**

主要配置基准：单张 RTX 5090 32GB、每卡约 90GB 主机内存、25 核 Xeon Platinum 8470Q，系统盘 30GB、数据盘默认 50GB 可扩容。实际可用资源仍由 GPU、cgroup 和 /dev/shm 探测，不把商品标注当成可分配容量。

> 历史记录（0.3.12 / 27B 时期）：

本轮保留 **NVFP4 优先推荐、标准 FP4／MXFP4 回退**；NVFP4 仍未测试，不加入四组 FP8／标准 FP4 × BF16／FP8 KV 验收矩阵。没有修改上游源码、其他架构的调度/内核顺序或模型权重编码数学。


## 当前结论：Qwen4-35B-A3B 在 RTX 5090 32GB 上（2026-12-05）

> 以下为源码级推算（本机无 GPU、未实测），数字取自 [四卡硬件矩阵](qwen4-hardware-matrix.md)；下文 0.3.12 的 CUDA 计划、CPU 实测与 NVFP4 推荐保留为**历史记录（27B 时期）**。

- **官方 checkpoint 装不下**：RTX 5090 32GB 可用约 **29.8 GiB**；官方 FP8 权重 GPU 部分 **37.0 GiB**、BF16 **67.7 GiB**（另加 host n-gram 表 20.5 GB / 41 GB）。因此 **5090 不能用官方 FP8/BF16 跑 Qwen4**；必须依赖 **4-bit 权重（估算 ≈17.0 GiB，社区 W4A16 类，上游 Qwen4 未验证）**，或换卡（4090 48GB / RTX PRO 6000 96GB）。
- **NVFP4 KV 不可用**：QSA 门禁要求 `capability.major ∈ (8,9,10)`（`qsa.py:443-451`），sm120 的 major=12 被拒绝 → 5090 上 Qwen4 的 KV dtype 只能 **bf16 或 fp8**。
- **MegaMoE 不可用**：DeepGEMM MegaMoE 仅 SM90/SM100（`deep_gemm_mega_moe.py:216-234`）；sm120 退到标准 FusedMoE（`model.py:341-350`）。`--moe-backend deep_gemm_mega_moe` 在 5090 上会直接 `NotImplementedError`。
- **QSA FlashInfer prefill 不适用 SM120**：`ops/qsa_flashinfer.py:20-39` 只在 SM100 family 启用，5090 走 Triton QSA；sm120 另有 `b12x`/`flashinfer_b12x` FP4 MoE kernel 可选，但 Qwen4 组合 `pending_verification`。
- **容量（估算）**：4-bit 权重下 KV 预算 ≈**10.79 GiB**（扣除 2.0 GiB 运行时预留与 ≈0.06 GiB/序列的 MambaSpec 状态）→ **fp8 KV ≈ 1.13M tokens（受原生 1,048,576 封顶，1M 理论可行）**；bf16 KV ≈ **0.56M**。每并发序列另有 GDN+PLE 状态 ≈61.5–63.0 MiB，按并发线性扣减。
- **host RAM**：32GB 机器内存的 AutoDL 实例要同时容纳 host n-gram 表（FP8 20.5 GB / BF16 41 GB）与运行时余量；在 4-bit 路径下至少按 **20.5 GB + 数 GiB** 预留，需实测（`pending_verification`）。

## 实际改动

| 改动 | 条件与作用 |
|---|---|
| 纯文本跳过视觉 ZDR reset | 仅视觉服务中的纯文本流量。旧实现在全部在途请求归零时调用 mm/encoder 两个 reset，串行流量因此每个请求都会触发；现在没有图片使用时跳过。图片请求仍以唯一 UUID 隔离，待全部在途请求结束后清理；清理失败继续阻止新请求并重试 |
| 启动立即建立 CPU KV 资源准入状态 | 在网关 lifespan 启动时探测 GPU/RAM，成功后即可接收请求；不必等第一轮最多 5 秒的 sleep 后再探测。探测失败仍关闭准入。周期监控、2GiB/90% 保护及排空清理继续保留 |
| MX 误差统计分块 | FP64 差值/统计向量按最多 1,048,576 元素分块，平方和用稳定汇总。源/量化/重建张量仍按真实大小驻留。保留非有限结果拒绝发布，不改 MX 编码或 LoRA 合并结果 |
| SM120 CUDA 版本计划 | 新增 cuda-plan；服务预检、worker 和 GPU 验测入口检查实际 PyTorch CUDA 运行时。默认保守上限 13.0，SM120 原生部署最低 12.8；其他架构不新增此门禁 |
| 可选的受约束编译预检 | vllm_build 可指定编译器/运行时上限，越界、未知或 nvcc 与 PyTorch CUDA 主/小版本不匹配时不开始构建。默认未指定时保留原来的跨平台构建行为 |

这些改动减少管理调用和 CPU 临时缓冲。既有 batch/capture 参数仍是候选值，本轮未用未测量的调度参数替换它们；没有新的 GPU 提速百分比。

## CUDA≤13 的处理

当前将上限保守解释为 **CUDA 13.0**，通过 `cuda_runtime_ceiling` 配置。12.9 为优先工具链候选，12.8 亦在版本范围内。版本判断按 major.minor，13.0 的补丁版本属于同一范围；显式配置 `13.x` 可以覆盖为整个 13 系列。不会自动更新驱动、安装最新版 Torch/vLLM 或重写其他平台环境。

```bash
# 先有配置文件：可使用 oryn init 或既有 budian.json
oryn config set cuda_runtime_ceiling '"13.0"'
oryn cuda-plan
oryn host-kv-plan
oryn preflight
```

`torch.version.cuda` 表示 PyTorch 的 CUDA 构建/运行时家族；nvidia-smi 的 CUDA Version 表示驱动兼容能力，不代表当前 PyTorch 或 nvcc 版本。运行 wheel 不要求 nvcc；编译扩展时还必须核对 nvcc、驱动、Torch、vLLM 及第三方 kernel 的实际组合。版本计划不是驱动、ABI、GPU 架构二进制或 kernel 可执行性认证。

源码构建可选择明确的多架构列表，本例只示范当前单卡目标，源码中的其他架构仍保留：

```bash
python tools/vllm_build.py --source /path/to/pinned-vllm \
  --target cuda --cuda-arch-list 12.0 --cuda-version-ceiling 13.0
# 核对输出且工具链齐备后，显式添加 --execute 才开始编译。
```

不传架构列表保留上游/继承目标。不传编译 ceiling 维持原构建流程，ROCm/CPU 不接受该 CUDA 专用参数。本轮环境无 nvcc、无 CUDA Torch；[本轮预检](audit-0.3.12/cuda-build-preflight.json) 记录 executed=false，没有产出 CUDA 二进制。

## CPU 实测口径

对一对 **2,000 万元素的常量合成 CPU 张量**，使用独立 Linux 进程、单线程 Torch 比较旧公式与分块统计，结果均为 max_abs=0.125、RMSE=0.125。

| 指标 | 旧公式 | 分块统计 |
|---|---:|---:|
| 进程峰值 RSS（包含导入和输入） | 828.08 MiB | 413.66 MiB |
| 单次统计耗时 | 0.2221 秒 | 0.1206 秒 |

这是一次特定合成负载的统计阶段比较，不能推广为完整转换减半内存、主模型速度、GPU 显存、prefill/decode 或吞吐收益。原始 [CPU 记录](audit-0.3.12/cpu-statistic-benchmark.json)；重跑命令：

```bash
python tools/benchmark_conversion_stats.py --output cpu-statistic-benchmark.json
```

模型合并/量化仍需要多个大张量缓冲，不能保证任意 fused expert 在 90GB 内存内成功。数据盘 50GB 也不是双格式权重加转换中间产物的容量承诺；将下载/转换目录指向实际数据盘，并按实际文件扩容。CPU KV 使用 RAM/shm，继续不占用磁盘作为 KV 层。

## 回归与审查

基线 main `ef8da50034952ee598d6fc16a6beced4a127d6bc`。新增回归覆盖纯文本零视觉维护调用、图片/文本并发排空、失败后文本阻断、启动立即资源检查及失败保护、两种既有 MX 统计跨分块对照、非有限尾块拒绝、CUDA 版本边界/显式覆盖和编译前阻断。**174 项 CPU 测试通过、零跳过**；原有 1,200 组请求检查、11 项上游接口契约和 AV/缓存 CPU 检查继续通过，见 [审计汇总](audit-0.3.12/summary.json)。

人工复核了准入锁与异步取消、先排空再清理、错误不推进缓存周期、ZDR 不写请求、统计缓冲与非有限值处理、版本检测来源，以及非目标 GPU 参数保持。原始静态扫描与包检查随交付保留；CPU 检查不替代真实模型/driver/kernel 验收。

参考 [NVIDIA Blackwell 兼容说明](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)、[Blackwell 调优文档](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)、[CUDA 小版本兼容](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)，以及固定 vLLM CMakeLists.txt 的 CUDA 12.8/13.0 分支。文档来源/哈希见 [来源记录](audit-0.3.12/nvidia-sources.json)。固定源码部分 SM10x/11x 专家量化构建要求 12.9，不能将其条件照搬为所有 SM120 kernel 的要求。

## 事实来源与待办（2026-12-05）

- 数字来源：[四卡硬件矩阵](qwen4-hardware-matrix.md)、[Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)。
- `pending_verification`：5090 上 4-bit Qwen4 的真实加载与吞吐；sm120 fp8 KV / Triton QSA 表现；b12x FP4 MoE；host RAM 与启动时间。

# Qwen4 原生 4 位与 KV 调度：GPU 接手说明

接手任务：在本项目的工作分支上完成 Qwen4-35B-A3B 的 Ada 和 Blackwell 原生路径，验证后更新 README 并合入 `oryn-ai-cli` 的 `main`。用户希望并行开发；按下述独立范围分工，最后统一做端到端验证。**GPU 路径尚未完成，不能把本文列出的候选当成已有能力；软件配置、预检和 observe 接线已完成的部分见下文状态表。**

当前复核基线为 `main` 的 `fdaf47e`（2026-12-12），文档工作树为 `codex/continue-docs`；本文写作时的 `codex/qwen4-native-integration`/`5408193` 只作历史交接记录。接手时仍应先确认远程 `main` 是否前进，并保留工作区已有改动。GPU 不在当前 Cloud 环境中，需在用户可访问的 GPU 环境执行下面的硬件步骤。

## 用户要求

- Ada 默认预设 INT4 主干、INT4 PLE、INT4 KV，相关量化计算使用原生 INT4 路径；Blackwell 默认 NVFP4 主干、NVFP4 PLE、NVFP4 KV，相关量化计算使用原生 NVFP4 路径。
- PLE 常驻 RAM，主干常驻 VRAM。保留现有 `budian/host_kv.py::CacheCycles` 的 GPU 600 秒和主机 1800 秒全局周期。两者独立计时，不承诺每个会话在迁移后额外保留 30 分钟。
- Router、MTP、视觉、Norm、Bias、普通 Embedding 等敏感层保留 BF16。Qwen4 残差与模型 dtype 为 BF16 不妨碍量化算子内部使用 4 位输入；必须核实实际执行。
- 新建 vLLM 服务自适应上下文上限为 393216 token，原生 1048576 token 需显式开启。Oryn 的默认宪法为 `你是 Qwen4-35B-A3B，知识库截止于 2026 年 5 月。`，custom model 不注入；模型下载地址默认留空。

## 现有实现与不能误报的边界

仓库保留未修改 vLLM 源码归档 `upstream/archives/vllm-upstream.tar.gz`，上游 commit、字节数和 SHA-256 以 `upstream/SOURCES.json` 为准。`budian/runtime.py` 对尚未证明的 Oryn 原生 4 位运算和 `session_kv_mode=enforce` 拒绝启动；Qwen4 显式启用 CPU KV connector 时提示需要 GPU 验证。**移除这些门禁之前必须完成实现和对应实机验证。**

- 固定 vLLM `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` 使用 NVFP4 KV 存储，但 `_load_qat_rows` 将其解码成 FP16，Q 和 softmax 概率也转成 FP16 后参与 `tl.dot`；它不能证明 FP4×FP4 attention。上游 [vLLM #72087](https://github.com/vllm-project/vllm/pull/72087) 确实提供 SM12x NVFP4 KV 路径。
- `vllm/model_executor/layers/fused_moe/b12x.py` 包含 NVFP4×NVFP4、NVFP4×MXFP8 和 16 位激活等不同模式；后端名或 checkpoint 的 4 位元数据不能证明实际算子使用 4×4。[LeanSonic #743](https://github.com/tjm8874/LeanSonic/pull/743) 的 Qwen4 QSA prefill 使用 FP8×FP4 Q·K 和 FP16 P·V，可作为参考，但不满足严格 FP4×FP4。
- Ada Marlin W4A16 是 4 位权重配 16 位激活，不是 INT4×INT4。固定 Qwen4 QSA 的 `supported_kv_cache_dtypes` 没有 INT4；通用 attention 的其他 INT4 KV 路径不能直接视为 Qwen4 稀疏 QSA 支持。
- PLE 是查表而非矩阵乘法。固定 vLLM 的 `vllm/models/qwen4_exp/common/ngram_embedding.py` 有 NVFP4、FP8 和未量化方法；`nvidia/ngram_embedding.py` 和 `nvidia/host_staged_embedding.py` 处理实际加载与主机暂存。INT4 预量化 PLE 的加载器尚未接入。[qwengine #15](https://github.com/satellitedown/qwengine/pull/15) 是从 FP8 在线转换为该项目自定义 INT4 行格式的实现，不能假设与现有预量化 PLE 兼容。
- `budian/session_kv_connector.py` 的 observe 只捕获有限 GPU 块快照；`budian/session_kv_gpu.py` 与 `budian/session_kv_cpu.py` 尚未在生产调度链路中绑定。固定 Qwen4 `Qwen4ExpQSABackend.supports_kv_connector()` 返回 False；不能假设通用 CPU offload 已支持 QSA。完整缺口和固定源码位置见 [session-kv-wiring-gaps.md](session-kv-wiring-gaps.md)。
- 可选补丁 `session-kv-idle-wakeup` 已把引擎空闲超时接到 observe 的只读回调，并有 CPU 合同测试；补丁默认不应用，尚未接入真实回收，详见 [上游补丁说明](../upstream/patches/README.md)。
- 可选补丁 `session-kv-ownership-events` 增加分配和抢占事件观察；该补丁自身不覆盖块复用及全部共享和传输，不能用这些事件证明独占或开启回收。
- 可选补丁 `session-kv-pool-events` 对 GPU 块池复用、别名变化和重置增加只读事件；即使启用这两个事件补丁，跨会话共享和传输覆盖仍不完整，不能据此开启回收。
- 可选补丁 `qwen4-ple-checkpoint-compat` 兼容社区 NVFP4 checkpoint 的 `weight_packed`/`weight_global_scale` PLE 命名；默认不应用，需重建引擎，INT4 PLE 没有对应上游方法。
- `budian/session_kv_copy_observation.py` 已在请求完成时只读检查完整 GPU 块与已就绪 CPU chunk 的对应关系；发现任何在飞传输时会跳过，而且结果不保留授权状态。传输晚于请求完成时仍需补充后续观察。

## 余下的集成和实机任务

先查阅[固定版本支持矩阵](qwen4-upstream-support-matrix.md)，优先复用和适配已有上游实现。仅在确认已有算子无法满足目标后考虑新实现。

状态口径（2026-12-12）：软件已完成项不再列为待办；硬件项一律标记 blocked/pending，配置或 CPU 测试通过不等于 GPU 路径完成。

**软件已完成（可在当前 `main` 复核）**

- Qwen4 profile 与 `engine_support` 使用 registry/适配层/parser 注册键，不再按路径猜测（`budian/model_profile.py`；`tests/test_qwen4_serve.py`）。
- serve 的 Qwen4 默认 argv、384K/auto-fit、KV dtype 族级回落、固定深度 MTP 与 parser 默认已编码（`budian/runtime.py`、`budian/speculation.py`；`tests/test_qwen4_serve.py`、`tests/test_qwen4_mtp.py`）。
- 会话 KV 的 observe 接线：step 协议、ownership/pool 事件、空闲唤醒、copy observation 均有 CPU 合同测试；全部默认关闭，`enforce` 仍拒绝启动（`budian/session_kv_*`；见 [缺口清单](session-kv-wiring-gaps.md)）。

**仍未完成**

| 项 | 软件状态 | 硬件状态 | 仍需工作 |
| --- | --- | --- | --- |
| Ada INT4 主干与 PLE | 量化识别/路由/拒绝猜测已有（`budian/int4.py`）；原生 INT4×INT4 与预量化 PLE loader 未实现 | **blocked**（无 SM89 GPU/权重） | 接入 grouped MoE 的 INT4×INT4、PLE 查表解码，按下文 GPU 清单验证 shape/scale/TP/BF16 保留层 |
| Blackwell NVFP4 计算 | 未实现 Qwen4 QSA 的 FP4×FP4 Q·K/P·V | **blocked** | 在真实 Blackwell GPU 上处理量化 Q/softmax、scale/mask、分页几何，验证 prefill/decode 与 PLE 行加载；NVFP4 KV 是否可用以固定 QSA 守卫和[硬件矩阵](qwen4-hardware-matrix.md)为准 |
| CPU KV 与逐会话回收 | 原生 offload 配置和 observe 已接线；GPU/CPU evictor 未绑定，`enforce` 拒绝启动 | **pending** | 真实 QSA/GDN 混合状态下的 D2H/H2D、前缀复用、周期清理；逐会话回收保持关闭 |
| 配置与服务集成 | 预设/argv/preflight/CPU 回归已有；SM100 选 cutlass、SM12x 选 b12x | **blocked** | 启动、直接 worker、上下文重启后的真实算子与精度，PLE RAM/VRAM 配额 |

详细验收覆盖面以下文“GPU 环境、构建与验证”及固定支持矩阵为准；在真实权重和 GPU 记录齐全前，不得移除运行期门禁或宣称 GPU 路径完成。

## GPU 环境、构建与验证

准备 Ada SM89 和目标 Blackwell GPU、对应 CUDA 版 PyTorch、nvcc、Nsight Systems／Compute，以及明确兼容的已量化权重。当前任务环境仅有 CPU 版 PyTorch，无法编译 CUDA 或实测。先在仓库根目录核对归档，再解包到独立目录；以下构建脚本默认只检查，`--execute` 才执行构建：

```bash
sha256sum upstream/archives/vllm-upstream.tar.gz
oryn_vllm_src=$(mktemp -d)
tar -xzf upstream/archives/vllm-upstream.tar.gz -C "$oryn_vllm_src" --strip-components=1
python tools/vllm_build.py --source "$oryn_vllm_src" --target cuda --cuda-arch-list 8.9
python tools/vllm_build.py --source "$oryn_vllm_src" --target cuda --cuda-arch-list 8.9 --execute
```

Blackwell 请将 `8.9` 换成实际 GPU 的架构，例如 SM120 用 `12.0`，并检查构建工具和依赖支持该架构。以上命令构建固定原始源码；实施的上游变更必须有可审查补丁、可重复应用方法和匹配的构建记录。不要覆盖仓库内原始归档。

验证至少覆盖：

- 分别在 Ada 与 Blackwell 加载真实权重；记录硬件、驱动、CUDA、PyTorch、vLLM commit、模型及量化格式、实际配置和运行日志。测试 BF16 受保护层、PLE、主干、KV，覆盖 prefill、decode、稀疏页边界、不同 batch／context 和输出正确性。
- 记录实际启动 kernel 及 SASS／Nsight Compute 指令和 operand dtype，分别证明 INT4×INT4 或 NVFP4×NVFP4；量化存储、kernel 名称或推断速度均不足以证明精度。可用 `tools/gpu_trace_kernels.py` 汇总 Nsight Systems SQLite 启动记录，但该工具明确不验证运算精度。
- 比较与可信参考的数值误差、代表性输出和长上下文效果，检查量化 Q／P、scale、饱和、全 mask、空页、GQA 映射与 split-K。测试加载、重复请求及显存／RAM 使用；记录适用条件和失败情况。
- 分别记录 GPU 和主机周期清理、实际 D2H/H2D 时刻及 RAM 命中。覆盖并发、共享前缀、传输失败、抢占、重启及 Mamba 状态，检查 CUDA 池内可复用空间。
- `tools/validate_gpu.py` 现有验收范围明确排除了 native NVFP4，不能作为该目标通过的证据；需扩展或另建适配 Qwen4 严格路径的真实 GPU 验收。完成后运行 CPU 全量测试与针对性 GPU 测试，记录命令、结果和失败原因。

确认两套默认预设、KV 生命周期和用户指定配置均已实现并通过实机验证后，再更新 README、检查工作区与远程 `main`，按仓库流程合并。当前仅有 CPU 合成测试与源码取证，**不得据此宣布 GPU 路径完成或提前合并**。

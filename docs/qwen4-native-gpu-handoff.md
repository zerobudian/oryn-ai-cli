# Qwen4 原生 4 位与 KV 调度：GPU 接手说明

接手任务：在本项目的工作分支上完成 Qwen4-35B-A3B 的 Ada 和 Blackwell 原生路径，验证后更新 README 并合入 `oryn-ai-cli` 的 `main`。用户希望并行开发；按下述独立范围分工，最后统一做端到端验证。**当前任务尚未完成，不能把本文列出的候选当成已有能力。**

当前工作分支为 `codex/qwen4-native-integration`，基于 `main` 的 `5408193`；接手时先确认分支是否已推送、远程 `main` 是否前进，并保留工作区已有改动。GPU 不在当前 Cloud 环境中，需在用户可访问的 GPU 环境执行下面的硬件步骤。

## 用户要求

- Ada 默认预设 INT4 主干、INT4 PLE、INT4 KV，相关量化计算使用原生 INT4 路径；Blackwell 默认 NVFP4 主干、NVFP4 PLE、NVFP4 KV，相关量化计算使用原生 NVFP4 路径。
- PLE 常驻 RAM，主干常驻 VRAM；每会话 KV 在 VRAM 空闲 10 分钟后转入 RAM，之后在 RAM 保留 30 分钟。时间应按实际成功迁移开始计算。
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
- `budian/session_kv_copy_observation.py` 已在请求完成时只读检查完整 GPU 块与已就绪 CPU chunk 的对应关系；发现任何在飞传输时会跳过，而且结果不保留授权状态。传输晚于请求完成时仍需补充后续观察。

## 并行实现任务

1. **Ada INT4 主干与 PLE。** 为 Qwen4 的 grouped MoE／其他量化主干算子接入可运行的 INT4×INT4 实现，检查 shape、专家路由、packing、scale、zero point、TP 和 BF16 保留层。为 PLE 增加与目标预量化格式明确匹配的 loader、RAM 存储及查表解码；不要把在线 FP8 重量化或 W4A16 当成已有 INT4 原生路径。将实现接入 `budian/int4.py`、`budian/model.py` 和 `budian/runtime.py` 的实际派发及自检，未知格式拒绝猜测。
2. **Blackwell NVFP4 计算。** 在固定 Qwen4 QSA 的 256 维、16 个 Q 头／2 个 KV 头、稀疏索引、分页和分块 scale 几何下，为 Q·K 与 P·V 实现并验证所要求的 FP4×FP4 计算；必须处理 Q 和 softmax 概率的量化、scale 与 mask，并验证 prefill 和 decode。NVFP4 KV 行当前为打包 E2M1 数据和每 16 个元素的 E4M3 scale。确认 MoE 所选实际模式为 NVFP4×NVFP4，防止 W4A16、W4A8 或模拟回退；验证 PLE 的 NVFP4 行加载和 RAM 查表。
3. **KV 10+30 真实接线。** 补齐 QSA 的 connector 兼容性及 hybrid/Mamba 状态处理；覆盖 prefix 命中、分配、抢占、匿名和跨会话共享、block 复用及 reset 的所有权。按真实 chunk 映射确认完整 CPU 副本和全部在飞传输，再在调度线程安全点执行 GPU／CPU 回收。引擎空闲时按下一到期时间唤醒，不忙轮询、不从后台线程直接修改块池。安全和容量信息不完整时继续拒绝回收；两个回收阶段的时钟都要从实际状态转移开始。
4. **配置及服务集成。** 只在以上功能具备并通过验证后，更新 Ada／Blackwell 默认选择、PLE RAM 与 VRAM 配额、CPU KV 默认策略、QSA 兼容性探测和 `budian/runtime.py` 对应门禁。保留 384K／1M、BF16 敏感层、精确宪法及自定义模型隔离的现有回归测试；更新 README 所有相关状态和启动示例。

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
- 真实验证会话 GPU 命中、10 分钟后 D2H 和 RAM 命中、再过 30 分钟 CPU 清理；覆盖共享／匿名前缀、并发请求、传输失败、抢占、reset、重启及 Mamba 状态。验证 CUDA 池内可复用空间，不把预分配池未释放给系统当作回收失败。
- `tools/validate_gpu.py` 现有验收范围明确排除了 native NVFP4，不能作为该目标通过的证据；需扩展或另建适配 Qwen4 严格路径的真实 GPU 验收。完成后运行 CPU 全量测试与针对性 GPU 测试，记录命令、结果和失败原因。

确认两套默认预设、KV 生命周期和用户指定配置均已实现并通过实机验证后，再更新 README、检查工作区与远程 `main`，按仓库流程合并。当前仅有 CPU 合成测试与源码取证，**不得据此宣布 GPU 路径完成或提前合并**。

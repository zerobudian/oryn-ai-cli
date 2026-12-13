# 下一阶段路线：Qwen4-35B-A3B

> 本文区分**历史事实**与**当前目标**。历史验收/审计/交付记录（`docs/audit-*`、`docs/gpu-*-acceptance*`、`docs/delivery-*`、`docs/performance/*`）保留原样，不代表当前目标；本文不把计划、上游 recipe 默认值或源码级推算写成"已交付/已验收"。
> 目标模型事实见 [Qwen4-35B-A3B 说明](qwen4-35b-a3b.md)；引擎支持见 [vLLM 支持取证](qwen4-vllm-support.md)；硬件算式见 [硬件矩阵](qwen4-hardware-matrix.md)。

## 0. 历史事实（保留，不再作为当前目标）

- 0.8.0 已交付独立 systemd 监控、受控升级/回退和持续 CPU 故障验证；逐会话 KV 仍未实现。
- 更早版本的计划以"自有 35B FP8 + LoRA"或"千问 27B MTP（稠密、264K 目标）"为方向；当时的 4090 48GB、32 并发主档/48 并发扩展档、INT4/MXFP4 × BF16/FP8 KV 四组验收矩阵，都是**当时假设**，没有对应权重或实机验收数据。用户提供的 [2026-11-13 MTP 性能报告](performance/user-mtp-report-2026-11-13.md) 是旧目标的对照材料，不能移植到新目标。
- 旧目标"权重尚未训练完成、仓库地址留空"的状态已结束：新目标模型权重已发布。

## 1. 当前目标

目标模型：**`Qwen/Qwen4-35B-A3B`**（Apache-2.0）。

- 形态：MoE **35B 总参 / 3B 激活**（+20B n-gram embedding、+2B MTP）；40 层 hybrid（30 层 Gated DeltaNet 线性注意力 + 10 层 Qwen Sparse Attention，每 4 层 1 个 full attention）；hidden 2048、16 Q/2 KV heads、head_dim 256、vocab 248320。
- 上下文：**原生 1,048,576 token**，mRoPE（`mrope_section=[11,11,10]`，`partial_rotary_factor=0.25`）。
- 稀疏注意力：DSA 式 indexer（budget 2048 tokens / compress ratio 4 / 4 n-heads / 1 kv-head / head_dim 128）。
- 多模态：视觉编码器 27 层 / hidden 1152 / patch 16；支持 image+video（**Oryn 网关目前只接图片**）。
- MTP：**1 层**，`mtp.hybrid=true`。
- 权重：官方只有 **BF16** 与 **FP8** 两个变体；无官方 4-bit/NVFP4/INT4。

引擎前提：Qwen4 需要 **vLLM main（最小 commit `937ab38`）或官方 `vllm/vllm-openai:qwen4` 镜像**；截至 2026-12-05 任何已发布 tag 都不含该支持。Oryn 锁定快照现为 `e6cb0014d5d6295c3cd09dc73208b024e8937d7e`（`previous_commit=1c6a23c270ec8278efe23a0bdec04487c4718e5a`），记录在 `docs/upstream-lock.json` 与 `upstream/SOURCES.json`；源码级支持判定通过（`budian/model_profile.py:engine_support`），**但没有 GPU 实测**。

精度与 KV 目标（来自官方 recipe，属声明默认值）：

- 权重：官方 BF16 或 FP8；默认挂载 recipe 的 FP8 变体（GPU 常驻约 39.7 GB，host n-gram 表约 20.5 GB）。
- KV：native **NVFP4 KV**（仅 SM100 家族自动采用；其他架构回落 FP8）+ **FP8 indexer cache**；BF16/FP8 KV 仍可按配置显式选择。

## 2. 当前目标的硬约束

| 约束 | 事实 | 来源 |
|---|---|---|
| 权重与 host 拆分 | GPU 常驻：BF16 72.7 GB（67.71 GiB）/ FP8 39.7 GB（36.97 GiB）；host n-gram：BF16 41 GB / FP8 20.5 GB；4-bit 估算约 18.2 GB（16.95 GiB）无官方产物 | [硬件矩阵](qwen4-hardware-matrix.md) §1.1 |
| KV 几何 | 10 个 full-attention 层：BF16 20,480 B/token（1M→20.0 GiB）、FP8 10,240 B、NVFP4 5,760 B；另有每序列约 0.0601–0.0615 GiB 的 GDN+PLE 状态占用同一 KV 池 | [硬件矩阵](qwen4-hardware-matrix.md) §1.2/§1.3 |
| 单卡结论 | 4090 48GB 可跑官方 FP8（1M 需 nvfp4 KV）；RTX PRO 6000 96GB 可跑 BF16/FP8（1M 用 fp8 KV）；4080/5090 32GB 装不下官方 FP8，必须 4-bit（`pending_verification`） | [硬件矩阵](qwen4-hardware-matrix.md) §0 |
| sm120 | RTX 5090 与 RTX PRO 6000（sm120）**都不能用 Qwen4 原生 NVFP4 KV**（QSA 要求 capability major ∈ {8,9,10}） | [硬件矩阵](qwen4-hardware-matrix.md) §2.3/§2.4 |
| MegaMoE | `deep_gemm_mega_moe` 仅 SM90/SM100；上述四张卡都不满足，只能用标准 FusedMoE（`moe_backend=auto`） | [硬件矩阵](qwen4-hardware-matrix.md) §3 |
| 模型 dtype | 必须 BF16（QSA 直接校验）；`fp8_e5m2` KV 被 QSA 拒绝；不支持 DCP/PCP、DBO/ubatch、KV 量化插件 | [vLLM 支持取证](qwen4-vllm-support.md) §3.2；[硬件矩阵](qwen4-hardware-matrix.md) §3 |
| Oryn 上下文上限 | 默认 `CONTEXT_LIMIT=384*1024`（393,216 token）用于准入/预算上限；`max_model_len` 本身可显式配置到 `NATIVE_CONTEXT_CEILING=1_048_576`，因此 1M 需显式 `--max-model-len 1048576`（或 `auto_fit_context=true` 时由 `--max-model-len -1` 让上游按显存决定），不是只能 `auto` | `budian/config.py:10-12,346` |
| 引擎可用性 | 已发布 vLLM 不可用；`pip install vllm` 得不到 Qwen4 支持；专用镜像 `vllm/vllm-openai:qwen4`（`pip: false`） | [vLLM 支持取证](qwen4-vllm-support.md) §8 |

## 3. 服务与调度目标（沿用既有方向，替换模型相关假设）

- **自适应仍是项目目标**：依据真实在途请求、排队、资源余量和后端能力调节策略；Standard 留余量，Ultra 在压力可控时更积极。配置的并发上限不等于实时负载，固定启动参数不伪称可热修改。
- **MTP**：Qwen4 固定深度（不启用 adaptive verification，原因 `qsa_pending_verification`），默认 `num_speculative_tokens=3`、`index_share_for_mtp_iteration=true`（官方 recipe）；接受率/收益必须实机配对测量，不能用旧目标或旧报告的数字。
- **MoE 调优先给搜索点**：`optimization.resolve/tuning_grid` 为声明 MoE 的模型加入 4096/8192/16384 token batch 候选，标注为 search point；目标是实测后再选，不声明赢家。
- **协议**：工具与推理解析器都用 `qwen4`（XML Qwen3-Coder 格式，但 parser 名不同）；模板缺失时才用 profile 默认并告警，不用 `qwen3_coder` 伪装。
- **多模态**：网关只支持内联图片；视频输入（`video_url`/`fps`）需要网关改造，暂列为未支持。
- **不再把"48GB 4090 + 27B 稠密 INT4 + 32 并发主档"当作当前目标**：Qwen4 的可行硬件组合与上下文上限按 §2 的矩阵重新评估；并发目标在实机容量测量后再定。

## 4. 验收顺序

1. 用 `oryn profile` / `oryn service-plan` 在新快照上确认声明 profile、KV 几何、引擎默认挂载项与 `engine_support`（CPU 可做）。
2. 在官方 qwen4 镜像/新快照环境里，用合成 config 核对 argv 与子进程环境（`tests/test_qwen4_serve.py` 覆盖）；再验证真实引擎接受这些 flag。
3. 真实权重加载：先小上下文固定长度，确认 BF16 dtype、FP8/权重格式、tokenizer（`--trust-remote-code`）、视觉塔（开/关）与 1 层 MTP 权重组都能加载。
4. 上下文/显存：按 §2 的 KV 与线性状态算式实测可用长度（1M 只能由 `--max-model-len -1` 的引擎自动 fit 决定），记录峰值显存。
5. MTP：固定深度 3 的 draft/verify 接受率、成本与质量配对测试；不启用 adaptive，除非实机证明可行。
6. 协议与多模态：真实工具调用/思考块解析、图片输入；视频列为未支持。
7. 性能与质量：TTFT/TPOT/吞吐/稳定性与 GSM8K/AIME 类质量入口；报告原始指标与未通过项，不写"已验收/已提速"。

## 5. 当前缺口（2026-12-12 状态）

状态口径：`已落地（软件）` 表示当前 `main` 有代码与 CPU 测试；`待实现（软件）` 表示不依赖 GPU 仍可推进；`blocked` 表示缺真实权重/GPU；`pending` 表示需实机测量。配置或 CPU 测试通过不等于硬件验收。

**已落地（软件，仍待实机）**

- Qwen4 profile、`engine_support` 的 registry/适配层判据、serve 默认 argv、384K/auto-fit（`--max-model-len -1`）、KV dtype 族级回落、固定深度 MTP 与 `qwen4` parser 默认（`budian/model_profile.py`、`budian/runtime.py`、`budian/speculation.py`；`tests/test_qwen4_serve.py`、`tests/test_qwen4_mtp.py`）。
- 会话 KV 的 observe 接线：step 协议、ownership/pool 事件、空闲唤醒和 copy observation（`budian/session_kv_*`；见 [缺口清单](session-kv-wiring-gaps.md)）。全部默认关闭，`enforce` 仍拒绝启动。

| 缺口 | 状态 | 依据/下一步 |
| --- | --- | --- |
| 没有任何 Qwen4 权重 + GPU 的启动、forward、质量或性能实测 | **blocked** | 需真实权重与目标 GPU；当前只有源码/CPU 证据 |
| 官方 FP8/BF16 在 4090 48GB / RTX PRO 6000 96GB 的可用上下文与峰值显存 | **blocked** | 按 §2 算式实测，记录峰值与失败条件 |
| 4-bit（社区 W4A16/NVFP4）加载链 | **部分软件支持，硬件 blocked** | NVFP4 packed PLE 命名兼容补丁与 `prepare_qwen4_ple_checkpoint.py` 已加入（默认关闭）；INT4 PLE 无上游 loader；权重与真机验收仍缺 |
| Qwen4 + NVFP4 KV、MegaMoE 组合 | **blocked** | sm89 未验证、sm120 明确拒绝；需 SM100 实机 |
| Qwen4 MTP 收益、额外 KV 占用、adaptive verification 可行性 | **blocked** | 当前固定深度 3，AV 族级关闭；需配对实机测量 |
| N-gram/PLE host 表在部署形态下的 RAM 预算与启动时间 | **pending** | 需真实权重与 host 配置测量 |
| 384K 默认上限与 1M 显式配置 | **已落地（软件），实机 pending** | `CONTEXT_LIMIT=384*1024`；`max_model_len` 可显式到 `NATIVE_CONTEXT_CEILING=1_048_576`；1M 的真实显存/稳定性未测 |
| 视频输入网关支持 | **待实现（软件）** | 目前只接内联图片；`video_url`/`fps` 未支持 |

路线中的功能是计划；没有对应权重、硬件和原始数据的结论保持 `pending_verification`，不应被描述为已交付。

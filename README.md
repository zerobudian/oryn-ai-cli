# Oryn AI CLI

A Budian project, powered by vLLM/CUDA and Apple MLX.

**用更少的资源，理解真实的人，做好真实的事。**

## 当前状态

| 方向 | 状态 |
|---|---|
| 重点模式 | **Ultra**：单请求低延迟 / 多请求吞吐；Standard 保留 |
| 目标模型 | **`Qwen/Qwen4-35B-A3B`**：MoE 35B 总参 / 3B 激活，40 层 hybrid（30 线性 + 10 稀疏全注意力），原生 1M 上下文，1 层 MTP，含视觉编码器。见 [Qwen4 目标模型说明](docs/qwen4-35b-a3b.md) |
| 目标组合 | Blackwell：NVFP4 权重 + NVFP4 KV；Ada：INT4 权重 + INT4 KV。当前上游 Qwen4 QSA 尚未接入 INT4 KV，INT4 PLE 也未在锁定 vLLM 中确认，Ada 组合尚未完成。社区转换 `zerobudian/Qwen4-35B-A3B-NVFP4`（W4A4）与 `...-INT4`（W4A16）已发布元数据；NVFP4 PLE 需可选命名兼容补丁，INT4 是 W4A16 且 PLE 需替换，均待权重与真机验收 |
| 引擎 | 仓库包含 vLLM 源码快照 `e6cb0014`，其中含 Qwen4 Day 0 支持及 SM12x 的 NVFP4 QSA 路径；仍须安装匹配硬件的 vLLM 构建，源码归档不会自动安装引擎（见 `docs/upstream-lock.json`） |
| 主力硬件 | Ada 和 Blackwell；真实权重、硬件容量、精度和性能仍需实机验收 |
| Apple Silicon | 实验性兼容测试（MLX-LM / MLX-VLM） |

[Qwen4 上游分派矩阵与十项 PR 核对](docs/qwen4-upstream-support-matrix.md)

**启动限制**：当前严格 Oryn 模式仍会阻止启动。Ada 的 QSA INT4 KV 缺少兼容入口，SM120 的 NVFP4 KV 在 attention 内解码为 FP16。自动预设要求主干 W4A4，拒绝仅量化权重的 W4A16 配方。

Qwen4 自动预设按所选 GPU 校验：Ada 目标 INT4，Blackwell 目标 NVFP4；含 PLE 的 Blackwell 模型须声明 `ple_embedding_dtype=nvfp4`，或由 ModelOpt 混合量化配置逐层指定 NVFP4 PLE。识别到兼容的 NVFP4 专家权重时，SM12x 选择上游 `b12x`，SM100 选择 `cutlass`，并请求严格量化方案。宪法注入与硬件分派分开控制；自定义模型显式指定量化或后端时保留手动选择。当前缺少的 INT4 路径和尚未满足严格 4 位 attention 的实现仍会在启动检查中报告，不能仅凭预设或量化存储声称 GPU 计算已验收。

验收边界见[阶段验收报告](docs/gpu-5090-acceptance-2026-11-22.md)（**历史记录**，目标是旧模型）与[交付说明](docs/delivery-2026-11-22.md)；方向见[模型路线](docs/next-phase-roadmap.md)、[Qwen4 目标模型](docs/qwen4-35b-a3b.md)、[Apple Silicon](docs/apple-silicon.md)。

## 项目精神

以更少的资源，理解真实的人，做好真实的事。只取经验、自己判断；诚实不自欺；先观察再行动；完成事，而不是表演流程。完整原则见[项目宪法](docs/constitution.md)。

## 30 秒快速启动

先安装匹配的 CUDA/PyTorch 与含 Qwen4 支持的 vLLM，再安装本项目。仓库内 `upstream/archives/vllm-upstream.tar.gz` 保留了固定源码，可先按 `upstream/SOURCES.json` 核对 SHA-256 后解包并依据其安装文档构建；归档本身不会安装 CUDA 或 vLLM。SM12x 的 NVFP4 KV 需要包含 PR #72087 的引擎构建。

```bash
python -m pip install .

# 先看声明 profile 与已安装引擎是否提供 Qwen4 支持（不需要权重/GPU）
oryn profile

# 将 /path/to/model 换成用户提供的模型路径；下载地址默认留空。
oryn serve /path/to/model --model-identity oryn --served-model-name budian --auto-fit-context

# 等价的关键参数（Oryn 从模型 profile 声明并自动拼装，显式覆盖见配置参考）
# --trust-remote-code
# --disable-flashinfer-autotune
# --attention-config.indexer_kv_dtype fp8
# --kv-cache-dtype nvfp4        （Blackwell 自动；SM12x 要求新 QSA 实现）
# --tool-call-parser qwen4 --reasoning-parser qwen4
# --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
# 环境变量 VLLM_USE_RUST_FRONTEND=1（只传给后端子进程）
```

首次 serve 会生成 `budian.json` 和 `.budian/api-key`（0600）。OpenAI 客户端使用该密钥与 `http://127.0.0.1:6006/v1`；也可预设 `BUDIAN_API_KEY` 或使用 `--api-key`。前台 Ctrl-C 停止，后台使用 `start` / `status` / `stop`。监控面板默认在 `127.0.0.1:8008`。

`--tool-call-parser` 必须与模板和输出格式一致；未指定时 Oryn 按"本地模板标记 → 声明 profile 默认"选择。Qwen4 的 tool/reasoning parser 名都是 `qwen4`（不存在 `qwen4_coder`，也不要用 `qwen3_coder` 伪装）。

## 主要特性

| 你想做的事 | Oryn 提供什么 |
|---|---|
| 像 vLLM 一样启动 | `oryn serve`；监听、上下文、并发、显存均可配置，也支持后台生命周期 |
| 接入已有客户端 | OpenAI Chat/Responses、Anthropic Messages，处理常见 SDK 字段差异 |
| 使用自己的权重 | 本地或远程仓库、下载前连通性探测、LoRA 映射合并与转换 |
| 选择精度 | Blackwell 可选择 NVFP4 权重与 NVFP4 KV；Ada 的 INT4 KV / PLE 仍待接入；量化存储不代表运算一定使用 4 位，见下方限制 |
| 消费级 GPU | 针对 Ada / Blackwell 选择引擎路径，实际加载和吞吐仍需对应硬件和权重验证。见 [硬件矩阵](docs/qwen4-hardware-matrix.md) |
| 数据留存 | 默认 ZDR；`data_retention` 才写请求日志，内存 KV 可单独关闭 |
| 本地前置判断 | 可选 decider，不调用分类 API；超时默认放行 |
| 验证优化 | 代码审查、性能与质量采集，已实现／估算／实测分开记录 |
| 目标模型自检 | `oryn profile` / `oryn service-plan` 报告声明 profile、KV 几何、引擎默认挂载项与已装 vLLM 是否提供 Qwen4 支持 |

目标模型的原生 1M 上下文、视觉、MTP 收益与 GPU 性能仍需对应权重和硬件验收；本文档不把 recipe 默认值当作已实测结论。新建 vLLM 服务默认自适应，目标上限为 384K（393,216 token），同时受模型和可用资源限制。引擎先以 `--max-model-len -1` 拟合；若结果高于配置上限，服务就绪前会重启并应用该上限。需要原生 1M 时显式指定 `--max-model-len 1048576`，并确认模型和硬件容量足够；已有配置不会自动覆盖。

## 配置与下载

```bash
oryn config show
# 如需远程下载，先自行设置 repository.repo_id 与 revision；默认均为空。
oryn config set auto_fit_context true
oryn profile
oryn config set api_compatibility strict
oryn config set retention kv
oryn start
oryn status
oryn stop
```

远程下载默认 `provider=auto`：先探测 HF，再回退 ModelScope；MC 需单独填写仓库、版本和 SHA256 清单。目标仓库已确定为 `Qwen/Qwen4-35B-A3B`（HF 主仓）与 `Qwen/Qwen4-35B-A3B-FP8`（官方 FP8 变体，ModelScope 有镜像），Oryn 默认不填入仓库 ID、也不会猜测或替换成其他模型。相对路径以配置文件目录为基准。详见[下载说明](docs/model-download.md)。

`verification_mode=standard` 只检查依赖、GPU、模型/context 与参数兼容性；缺少质量或性能凭证时报告未验证但不阻止启动。`verified` 保留严格指纹与逐张量证据门禁。

## 服务模式与运维

- **Ultra 为重点模式**：按实际并发区分单请求低延迟与多请求吞吐，保留压力收缩和静态回退。见 [Standard／Ultra](docs/standard-ultra.md)（[English](docs/standard-ultra.en.md)）。
- 自适应准入覆盖并发、token 预约、公平排队、动态 429 与 KV 压力联动；`--no-adaptive-admission` 恢复静态准入。见[自适应服务](docs/adaptive-serving.md)。
- 长期运行用 `oryn --config /absolute/path/oryn.json service-install --start` 安装 systemd 用户服务；监督进程会有限重启异常退出的 vLLM，中断请求不自动重放。见[无人值守服务](docs/unattended-service.md)。
- 仅显式设置 `--model-identity oryn` 时注入 Oryn 的系统提示词“你是 Qwen4-35B-A3B，知识库截止于 2026 年 5 月。”；默认身份为 `custom`，自定义模型不注入。切换模型时须重新显式指定 Oryn 身份。模板可配置；仅在包含 `{{ORYN_CURRENT_UTC}}` 时替换为服务器 UTC 时间。

## API

| 客户端 | 路径 | 鉴权 |
|---|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` | `Authorization: Bearer <key>` |
| OpenAI Responses | `POST /v1/responses` | `Authorization: Bearer <key>` |
| Anthropic Messages | `POST /v1/messages` | `x-api-key` 或 Bearer |

Anthropic SDK 的 base URL 填 `http://127.0.0.1:6006`，OpenAI SDK 填 `http://127.0.0.1:6006/v1`。默认兼容模式会忽略未知非关键字段、处理 null 与 token 别名；引擎边界字段（cache_salt、路由、priority、模板）由网关管理，客户端不能覆盖。Responses 为无状态实现（`store=false`），不提供数据库、后台任务或内置 web_search。

## 缓存、MTP 与决策

- Qwen4 的 PLE 表默认通过 vLLM `engram_config.cpu_offload` 驻留主机 RAM，主干不启用权重 CPU offload。CPU KV 池在启用时会预留 PLE 表所需内存；实际容量取决于权重格式、可用 RAM 和 `/dev/shm`。
- 固定 vLLM 的 SM12x QSA 路径会将 NVFP4 KV 解码为 FP16 后计算 attention；NVFP4 MoE 也可能选择不同的激活精度或回退内核。Oryn 严格预设会拒绝已知不满足 4 位计算要求的路径，不能仅凭权重或 KV 格式声称原生 4 位运算已验证。PLE 是查表操作，固定引擎会将选中行解码为激活精度。
- 其他引擎已有相关合并实现，例如 [LeanSonic QSA prefill](https://github.com/tjm8874/LeanSonic/pull/743) 的 FP8×FP4 Q·K 和 FP16 P·V，以及 [qwengine INT4 PLE](https://github.com/satellitedown/qwengine/pull/15) 的 INT4 表和 BF16 解码；这些内核尚未接入本项目固定的 vLLM。
- 默认 ZDR 允许内存前缀 KV，不写请求内容；`data_retention` 才落请求日志，`--no-kv-retention` 关闭 KV 保留。
- 逐会话 KV 三态为 `off / observe / enforce`；`observe` 只记录计划，`enforce` 因缺少 GPU 块归属与 CPU 逐 key 回收而拒绝启动。CPU 状态机的目标为 GPU 空闲 10 分钟后进入 RAM 阶段，再保留 30 分钟；真实迁移尚未实现，默认全局周期回收不提供逐会话保证。CPU KV 池默认关闭，需显式设置 `cpu_kv_cache_gib` 才能使用主机缓存。
- MTP 按模型结构、权重组和已装 vLLM 的加载器能力自动选择。Qwen4 使用固定深度 MTP：声明 1 层，默认 `num_speculative_tokens=3` 且 `index_share_for_mtp_iteration=true`（来自官方 recipe）；**Qwen4/QSA 默认不参与 adaptive verification**，原因 `qsa_pending_verification`，实机验证前不开启。hybrid/GDN 的其他模型同样固定深度。见 [MTP 自适应验证](docs/mtp-adaptive-verification.md)。
- 视频输入：vLLM 路径接受 OpenAI Chat Completions 的内联 Base64 `video_url`（MP4/WebM，可选 `fps` 1..120），只校验 Base64 框架、容器头、数量和字节预算，不解码视频帧；Apple/MLX 路径仍不支持视频。
- OpenJEV 已移除；decider 为可选、默认关闭的进程内模块，超时放行。见[决策报告](docs/gpu-and-local-decision.md)。

## 权重转换

```bash
python -m pip install '.[conversion]'
oryn conversion-template --adapter /path/to/adapter --output recipe.json
oryn convert --recipe recipe.json --adapter /path/to/adapter --output /path/to/new-checkpoint
```

模板覆盖实际张量并绑定基础/adapter 哈希；支持 BF16/F32、MXFP4、MXFP8。`budian_mx` 插件按显式前缀分配上游 kernel，不修改 vLLM 源码。CPU 数值检查不等于 GPU kernel 验收。见[转换说明](docs/conversion.md)。

## 文档、构建与审计

- [全部文档](docs/README.md)｜[配置参考](docs/configuration.md)｜[版本记录](docs/changelog.md)
- [Qwen4 目标模型](docs/qwen4-35b-a3b.md)｜[模型事实](docs/qwen4-model-facts.md)｜[vLLM 支持取证](docs/qwen4-vllm-support.md)｜[硬件矩阵](docs/qwen4-hardware-matrix.md)｜[上游支持矩阵](docs/qwen4-upstream-support-matrix.md)｜[量化路径](docs/qwen4-quantization.md)｜[GPU 实现与验收交接](docs/qwen4-native-gpu-handoff.md)
- [5090 阶段验收](docs/gpu-5090-acceptance-2026-11-22.md)（历史记录，旧模型）｜[交付说明](docs/delivery-2026-11-22.md)（历史记录）｜[首次 GPU 验收](docs/gpu-acceptance-2026-11-22.md)（历史记录）
- [Linux 构建记录](docs/linux-build.md)｜[上游源码与补丁](upstream/README.md)

```bash
python -m unittest discover -s tests -v
python tools/build.py
python tools/audit.py --output docs/audit-local --upstream /path/to/pinned/vllm
oryn-bench --cases /path/to/tokenizer-verified.jsonl
oryn-eval --cases /path/to/quality.jsonl --output quality-report.json
```

## 许可证

自有代码采用 [Apache 2.0 + NO CLAUDE License（ApacheNC-1.0）](LICENSE)：完整 Apache License 2.0 条款（含专利授权）加上第 10 条「排除 Anthropic」——除 Anthropic, PBC 及其关联方、代理与由其运营的自动化系统外，任何人可照常使用、修改和分发；普通用户与开发者不受影响。这是修改过的许可，不是 Apache License 2.0，也非 OSI 认可的开源许可。第三方归属与修改说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[NOTICE](NOTICE) 和 `licenses/`；[Apache-2.0 中文参考译文](licenses/Apache-2.0.zh-CN.md)仅对应第 1–9 节基础条款、不替代英文原文；模型权重授权需单独核对。

当前版本 **0.8.0**。历史版本见 [docs/changelog.md](docs/changelog.md)。

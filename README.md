# Oryn AI CLI

A Budian project, powered by vLLM/CUDA and Apple MLX.

**用更少的资源，理解真实的人，做好真实的事。**

## 当前状态

| 方向 | 状态 |
|---|---|
| 重点模式 | **Ultra**：单请求低延迟 / 多请求吞吐；Standard 保留 |
| 目标模型 | **`Qwen/Qwen4-35B-A3B`**：MoE 35B 总参 / 3B 激活，40 层 hybrid（30 线性 + 10 稀疏全注意力），原生 1M 上下文，1 层 MTP，含视觉编码器。见 [Qwen4 目标模型说明](docs/qwen4-35b-a3b.md) |
| 目标组合 | 官方 **BF16 / FP8 权重 + native NVFP4 KV（仅 SM100 自动）/ FP8 indexer**；无官方 4-bit 权重 |
| 引擎 | **需要 vLLM main（`937ab38` 及之后）或官方 `vllm/vllm-openai:qwen4` 镜像**；已发布 tag 均不含 Qwen4。Oryn 锁定快照为 `1c6a23c2`（见 `docs/upstream-lock.json`） |
| 主力硬件 | RTX 4090 48GB 可跑官方 FP8；RTX PRO 6000 96GB 可跑 BF16/FP8；4080/5090 32GB 需未验证的 4-bit |
| Apple Silicon | 实验性兼容测试（MLX-LM / MLX-VLM） |

验收边界见[阶段验收报告](docs/gpu-5090-acceptance-2026-11-22.md)（**历史记录**，目标是旧模型）与[交付说明](docs/delivery-2026-11-22.md)；方向见[模型路线](docs/next-phase-roadmap.md)、[Qwen4 目标模型](docs/qwen4-35b-a3b.md)、[Apple Silicon](docs/apple-silicon.md)。

## 项目精神

以更少的资源，理解真实的人，做好真实的事。只取经验、自己判断；诚实不自欺；先观察再行动；完成事，而不是表演流程。完整原则见[项目宪法](docs/constitution.md)。

## 30 秒快速启动

先安装匹配的 CUDA/PyTorch 与 **含 Qwen4 支持的 vLLM**（main / 官方 `vllm/vllm-openai:qwen4` 镜像），再安装本项目；Oryn 不替换用户的 GPU 工具链。**已发布的 vLLM 版本不能加载 Qwen4-35B-A3B。**

```bash
python -m pip install .

# 先看声明 profile 与已安装引擎是否提供 Qwen4 支持（不需要权重/GPU）
oryn profile

# 前台运行目标模型（默认自动带上 Qwen4 recipe 的挂载项）
oryn serve Qwen/Qwen4-35B-A3B-FP8 --served-model-name budian --auto-fit-context

# 等价的关键参数（Oryn 从模型 profile 声明并自动拼装，显式覆盖见配置参考）
# --trust-remote-code
# --disable-flashinfer-autotune
# --attention-config.indexer_kv_dtype fp8
# --kv-cache-dtype nvfp4        （仅 SM100 自动；sm89/sm120 回落 fp8 并告警）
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
| 选择精度 | 目标模型用官方 BF16／FP8 权重 + native NVFP4 KV（仅 SM100 自动）/ FP8 indexer；也支持 MXFP4／MXFP8／BF16 显式路径与其他模型的 FP8/INT4 |
| 消费级 GPU | RTX 4090 48GB 可跑官方 FP8；RTX PRO 6000 96GB 可跑 BF16/FP8；4080/5090 32GB 需未验证的 4-bit。见 [硬件矩阵](docs/qwen4-hardware-matrix.md) |
| 数据留存 | 默认 ZDR；`data_retention` 才写请求日志，内存 KV 可单独关闭 |
| 本地前置判断 | 可选 decider，不调用分类 API；超时默认放行 |
| 验证优化 | 代码审查、性能与质量采集，已实现／估算／实测分开记录 |
| 目标模型自检 | `oryn profile` / `oryn service-plan` 报告声明 profile、KV 几何、引擎默认挂载项与已装 vLLM 是否提供 Qwen4 支持 |

目标模型的原生 1M 上下文、视觉、MTP 收益与 GPU 性能仍需对应权重和硬件验收；本文档不把 recipe 默认值当作已实测结论。`max_model_len` 的 Oryn 校验上限当前仍是 264K（270,336 token）；`auto_fit_context` 会按上游约定传 `--max-model-len -1`，由引擎按显存自动 fit（profile 的 `max_model_len_auto` 只记录 recipe 允许 auto-fit，不产生单独的 `auto` argv）。是否放开固定配置上限另见 [Qwen4 说明](docs/qwen4-35b-a3b.md)。

## 配置与下载

```bash
oryn config show
oryn config set repository.repo_id Qwen/Qwen4-35B-A3B   # 官方 FP8 变体用 Qwen/Qwen4-35B-A3B-FP8（profile 在下载后从 config.json 解析）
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

- **Ultra 为重点模式**：按实际并发区分单请求低延迟与多请求吞吐，保留压力收缩和静态回退；目标模型组合为官方 BF16／FP8 权重 + native NVFP4 KV（仅 SM100）／FP8 KV。见 [Standard／Ultra](docs/standard-ultra.md)（[English](docs/standard-ultra.en.md)）。
- 自适应准入覆盖并发、token 预约、公平排队、动态 429 与 KV 压力联动；`--no-adaptive-admission` 恢复静态准入。见[自适应服务](docs/adaptive-serving.md)。
- 长期运行用 `oryn --config /absolute/path/oryn.json service-install --start` 安装 systemd 用户服务；监督进程会有限重启异常退出的 vLLM，中断请求不自动重放。见[无人值守服务](docs/unattended-service.md)。
- 服务端系统提示词默认启用，按服务器时钟注入 UTC；可关闭或替换，模板支持 `{{ORYN_CURRENT_UTC}}`。见[项目宪法](docs/constitution.md)。

## API

| 客户端 | 路径 | 鉴权 |
|---|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` | `Authorization: Bearer <key>` |
| OpenAI Responses | `POST /v1/responses` | `Authorization: Bearer <key>` |
| Anthropic Messages | `POST /v1/messages` | `x-api-key` 或 Bearer |

Anthropic SDK 的 base URL 填 `http://127.0.0.1:6006`，OpenAI SDK 填 `http://127.0.0.1:6006/v1`。默认兼容模式会忽略未知非关键字段、处理 null 与 token 别名；引擎边界字段（cache_salt、路由、priority、模板）由网关管理，客户端不能覆盖。Responses 为无状态实现（`store=false`），不提供数据库、后台任务或内置 web_search。

## 缓存、MTP 与决策

- 默认 ZDR 允许内存前缀 KV，不写请求内容；`data_retention` 才落请求日志，`--no-kv-retention` 关闭 KV 保留。
- 逐会话 KV 三态为 `off / observe / enforce`；`observe` 已在真实 vLLM 加载 out-of-tree spec，`enforce` 因缺少 GPU 块归属与 CPU 逐 key 回收而拒绝构建。全局周期回收仍为默认路径。
- MTP 按模型结构、权重组和已装 vLLM 的加载器能力自动选择。Qwen4 使用固定深度 MTP：声明 1 层，默认 `num_speculative_tokens=3` 且 `index_share_for_mtp_iteration=true`（来自官方 recipe）；**Qwen4/QSA 默认不参与 adaptive verification**，原因 `qsa_pending_verification`，实机验证前不开启。hybrid/GDN 的其他模型同样固定深度。见 [MTP 自适应验证](docs/mtp-adaptive-verification.md)。
- 视频输入：Qwen4 模型卡声明 image+video，但 Oryn 网关目前只接受内联 base64 图片，`video_url`/`fps` 路径未接入。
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
- [Qwen4 目标模型](docs/qwen4-35b-a3b.md)｜[模型事实](docs/qwen4-model-facts.md)｜[vLLM 支持取证](docs/qwen4-vllm-support.md)｜[硬件矩阵](docs/qwen4-hardware-matrix.md)｜[量化路径](docs/qwen4-quantization.md)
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

自有代码采用 [Apache License 2.0](LICENSE)；[中文参考译文](licenses/Apache-2.0.zh-CN.md)不替代英文原文。第三方归属与修改说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[NOTICE](NOTICE) 和 `licenses/`；模型权重授权需单独核对。

当前版本 **0.8.0**。历史版本见 [docs/changelog.md](docs/changelog.md)。

# Oryn AI CLI

A Budian project, powered by vLLM/CUDA and Apple MLX.

**用更少的资源，理解真实的人，做好真实的事。**

> **Blackwell 主力适配：推荐 RTX 5090 或 RTX PRO 6000 Blackwell。**
>
> Ada 专项方向转为 INT4，Blackwell 专项方向为 FP4；保留其他显卡源码。当前版本保留旧 FP8 兼容路径，BF16 仍用于敏感层和 KV。新目标模型采用 FP4／INT4 权重，后续不再投入 FP8 权重优化。CPU KV 已接入原生卸载接口、固定容量池与全局 GPU 10 分钟／CPU 30 分钟分层周期回收；Ada 32GB 上已完成首次真实搬运烟测（GPU→CPU 6.71GB、CPU→GPU 322MB），逐 token 数值等价与长稳验收仍待完成；见 [方案与边界](docs/blackwell-host-kv.md)和[首次 GPU 验收](docs/gpu-acceptance-2026-11-22.md)。
>
> **模型状态：对应模型尚未完成训练，HF／MC 仓库 URL 和 Repo ID 尚未确定，配置预留为空。** 不提供临时模型地址；填写真实地址后即可接入。MC 指魔搭社区（ModelScope）。

> **目标模型为千问 27B MTP。** Ada 面向 INT4，Blackwell 面向 FP4。Blackwell 的 NVFP4 仅预留原生加载兼容，标准 FP4／MXFP4 为备选。旧 FP8 权重路径保留兼容，本项目的新模型计划提供 INT4 和 FP4。相关精度和 MTP 效果仍待硬件与权重验收。见 [模型路线](docs/next-phase-roadmap.md)和[精度说明](docs/nvfp4-compatibility.md)。

> **主要部署基准：AutoDL 单卡 RTX 5090 32GB、每卡约 90GB RAM。** CUDA 上限默认保守按 **13.0**，优先选择匹配的 12.9／12.8 工具链；先运行 `oryn cuda-plan`。具体限制、CPU 内存优化和未验证项见 [5090 部署优化](docs/autodl-5090-optimization.md)。

> **Apple Silicon 图文后端：共享 CLI/API，文本走 MLX-LM、图片走 MLX-VLM。** 已通过随机小模型的真实 MLX CPU 图文烟测；Apple Metal 与真实 Oryn 权重尚未验收。默认 ZDR、单任务，工具/MTP/保留 KV 暂不支持；见 [Apple 使用](docs/apple-silicon.md) 和 [图片优化](docs/vision-optimization.md)。SM120 的 [置信度 D2H 实验补丁](upstream/patches/README.md) 仍默认关闭。

## 项目宗旨

Oryn AI CLI 希望让本地 AI 更容易运行、更方便接入，也更值得信任。我们以 vLLM 为基础，围绕实际模型、已有微调结果和手里的显卡，把模型加载、精度配置、接口与服务管理整理成一套容易使用的命令行工具。

有限的资源应当用在有价值的能力上。我们重视真实任务中的可用性、可靠性和成本；每一项优化都需要说明依据，每一个结果都应当能够核验。

## 我们为什么做

本地运行一个模型，常常还要处理下载、权重格式、显存、客户端字段和服务配置。即使模型已经训练好，这些工程细节也会挡住真正的使用。

我们希望把这些重复工作做好：让已有客户端更容易接入，让自己的微调权重得到正确处理，让不同显卡保有合适的运行路径，让用户能够决定数据如何留存。这样，有限的设备和预算才能服务于实际需求。

我们从前人的研究与工程中取经验，结合自己的真实条件作判断；依据新的证据修正方向。项目的长期精神见 [不点 AI 宪法与项目精神总纲](docs/constitution.md)，当前阶段的能力与边界在下文说明。

## 30 秒快速启动

先在目标机器安装匹配的 CUDA/PyTorch/vLLM，再安装本项目；不由 Budian 自动替换用户 GPU 工具链。

```bash
python -m pip install .
# 前台运行，使用已合并、带正确量化配置的本地模型
oryn serve /path/to/model --served-model-name budian --max-model-len 32768
# 常用参数沿用 vLLM 习惯
oryn serve /path/to/model --host 0.0.0.0 --port 6006 -tp 1 \
  --dtype bfloat16 --gpu-memory-utilization 0.85 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

`--tool-call-parser` 必须与实际模板和输出格式相符；未指定时从本地模板识别明确的 tool/think 标记，不按模型商品名猜测。可用 `--no-enable-auto-tool-choice` 关闭自动工具调用。

首次 serve 自动创建 budian.json，模型路径和参数保存到配置；首次未设置密钥时生成 `.budian/api-key`（0600），仅输出文件路径。OpenAI 客户端使用该文件中的密钥及 `http://127.0.0.1:6006/v1`。也可预先设置 `BUDIAN_API_KEY`，或使用 `--api-key`。前台 Ctrl-C 停止；后台仍支持 `start/status/stop`。

监督进程仍在运行时，vLLM 子进程意外退出会先清理旧进程，再按原有配置有限重启；默认最多 3 次，可设置 `backend_restart_limit` 为 0 关闭。中断的请求不会自动重放，监督进程自身退出、机器重启和启动超时等情况尚不由此恢复。

本地监控面板随服务在 `127.0.0.1:8008` 启动，打开即可查看，不需要浏览器填写 API 密钥。提供浅深色、中英文和独立资源曲线；端口映射及当前指标范围见 [监控面板说明](docs/dashboard.md)。

可用 `--mode standard` 或 `--mode ultra` 选择资源与准入策略。Ultra 根据当前实际请求数量区分单请求低延迟目标和多请求吞吐目标，保留手动覆盖、压力收缩与静态回退；运行时控制边界和未实测项见 [Standard／Ultra](docs/standard-ultra.md)。

长期运行可在首次确认模型就绪后使用 `oryn --config /absolute/path/oryn.json service-install --start` 安装并启用 systemd 用户服务。安装器报告开机保活所需的 linger 状态。面板显示加载/恢复阶段、实际上下文与启动配置；监控进程失败时独立恢复。首次部署与恢复边界见 [无人值守服务](docs/unattended-service.md)。

```bash
# HF 可选依赖；启动时解析并保存不可变 commit，再下载
python -m pip install '.[huggingface]'
oryn serve owner/model --revision COMMIT_OR_TAG --served-model-name budian
# 日常配置无需编辑源码
oryn config show
oryn config set max_model_len 131072
oryn config set api_compatibility strict
oryn config set retention kv
oryn start
oryn status
oryn stop
```

配置也支持 ModelScope（需文件 SHA256 清单）、本地路径、revision、下载目录、磁盘预留量和续传。相对路径以配置文件目录为基准；`budian --config custom.json ...` 和 `budian serve --config custom.json ...` 均可。

默认 `verification_mode=standard`：检查真实依赖、GPU、模型/adapter/context 和参数兼容性；缺少人工质量/性能凭证只报告未验证，不阻止启动。`verified` 模式保留严格的指纹、逐张量精度与验收证据门禁。standard 可启动不代表模型质量或 kernel 已经验证。

## 主要特性

默认提供 [自适应准入](docs/adaptive-serving.md)，覆盖并发、token 预约、有限公平排队、动态 429 与 KV 压力联动。新建 vLLM 配置默认以 264K（270336 token）为上下文目标，并在启动时按模型和可用显存调整。`oryn status` 显示实际生效值。`--no-adaptive-admission` 恢复静态准入。SM120 的 CPU MTP 优化按上游源码哈希校验，实验 GPU D2H 默认关闭。

| 你想做的事 | Oryn 提供什么 |
|---|---|
| 像使用 vLLM 一样启动模型 | `oryn serve` 启动服务，命令行配置监听地址、上下文、并发和显存；也支持后台启动、停止与查看状态 |
| 接入已有 AI 客户端 | OpenAI 兼容接口，默认处理常见工具调用和 SDK 字段差异，减少简单格式问题带来的接入阻力 |
| 使用自己的模型与微调结果 | 支持本地与远程仓库，下载前测试 HF／MC 连通性，默认 HF 优先、MC 备用；按真实权重和 LoRA 映射合并、转换 |
| 在有限显存里选择精度 | 提供 MXFP4／MXFP8／BF16 显式混合精度路径，KV Cache 精度单独配置；是否适合由实际模块、kernel 和质量验证决定 |
| 面向消费级与低成本云 GPU | 推荐 RTX 4090 走 INT4，RTX 5090、RTX PRO 6000 Blackwell 走 FP4。Ada 仅在明确识别 AWQ／GPTQ INT4 时选用专项调度候选，其他情况使用上游兼容路径 |
| 决定请求如何留存 | 默认 ZDR 允许内存 KV，data_retention 显式保留请求日志；内存 KV 与日志独立配置 |
| 在本地做前置判断 | 可选 decider 进程内决策，不调用分类 API；未完成或超时默认放行，默认关闭 |
| 看清改动是否有效 | 提供代码审查、性能与质量采集工具，把已实现、估算和实际测量分开记录 |

真实主模型的 264K 长上下文、视觉、MTP 与 GPU 性能仍需对应权重及环境验证。

## 可选服务端系统提示词

默认启用 Oryn 行为宪法：每条推理请求按服务器实际时钟生成 UTC 时间，放在宪法指定的位置，随后再放客户端系统指令。给 Codex 的实现说明不进入模型输入。可通过配置关闭或替换模板，然后重启服务：

```bash
oryn config set system_prompt_enabled false
# 重新启用，或按需设置自定义模板
oryn config set system_prompt_enabled true
oryn config set system_prompt '"自定义服务端提示词"'
```

Chat Completions 和 Responses 使用 system 消息注入；已有首条 system 消息时，服务端文本放在其内容之前，其余消息保持原顺序。原始文本 Completions 将这段文本加在原始 prompt 前。自定义模板可用 `{{ORYN_CURRENT_UTC}}` 指定时间位置；省略时时间放在模板开头。时间精确到分钟，每次请求重新读取。旧配置若已明确关闭，保留其设置；若旧配置的提示词为空，必须先填写非空内容再启用。

提示词会计入上下文预算；模型如何遵循指令仍取决于模型和聊天模板，普通 system 消息不会创建隐藏推理通道。配置文件、`config show` 和最近就绪配置会包含这段服务端文本；数据留存模式的请求日志也会包含送往后端的合并内容，ZDR 不写请求内容。

## 模型下载：HF 优先，MC 备用

默认 `repository.provider=auto`。开始远程下载前分别探测 Hugging Face（HF）与魔搭社区（MC／ModelScope）的连通性，优先使用 HF；HF 不可达或下载途中发生网络/临时服务故障时，尝试已配置的 MC 镜像。本地模型目录不联网。检测的是当前网络是否可用，不据此断言用户所在国家或地区。

**对应模型尚未完成训练，所以现在没有可用的官方模型 URL。** 默认 `repo_id`、`revision`、`path`、`modelscope_repo_id`、`modelscope_revision` 均为空字符串。程序会提示先配置，不会猜测仓库，也不会下载其他模型顶替。

HF 和 MC 的仓库命名、版本可能不同，MC 地址必须单独填写，并提供版本和文件 SHA256 清单。仓库不存在、鉴权失败或完整性校验失败会明确报错，不静默换模型。可以手动指定 `huggingface`、`modelscope` 或 `local`。完整配置和切换规则见 [下载说明](docs/model-download.md)。

## 我们参考什么

长期方向遵循 [不点 AI 宪法与项目精神总纲](docs/constitution.md)：理解人的真实目标，用证据修正判断，把能做的事完成。

工程上参考 [vLLM](https://github.com/vllm-project/vllm)、[NVIDIA 架构文档](docs/rtx-architecture-optimization.md) 和 [decider](https://github.com/Mapika/decider)。我们保留来源、许可证与修改说明，依据实际模型决定采用方式。完整上游源码及精确版本见 [upstream/](upstream/README.md)。

本仓库负责推理架构、权重转换与混合精度、CLI/API、缓存、本地决策和验证工具。总纲中的训练与 Agent 精神是共同参考；SFT 数据生产、LoRA 训练执行和 Agent 工作流不属于本仓库的实现范围。

## 默认 API 兼容行为

默认 API 端口 `6006`，支持三种接入方式：

| 客户端 | 生成路径 | 鉴权 |
|---|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` | `Authorization: Bearer <key>` |
| OpenAI Responses | `POST /v1/responses` | `Authorization: Bearer <key>` |
| Anthropic Messages | `POST /v1/messages` | `x-api-key: <key>` 或 Bearer |

Anthropic SDK 的 base URL 填 `http://127.0.0.1:6006`，OpenAI SDK 填 `http://127.0.0.1:6006/v1`。Messages 支持普通和流式文本、自定义工具调用与结果，以及在支持视觉的模型上使用内联 Base64 图片。文本 `POST /v1/messages/count_tokens` 使用 vLLM tokenizer。Anthropic 托管工具与扩展思考签名不在兼容范围内。

支持 `/v1/models`、Chat Completions、Completions、无状态 Responses（含文本和工具调用 SSE），以及 `/health`。

- 默认 `api_compatibility=compatible`：忽略未知非关键 SDK 字段、处理 null 默认值、token 字段别名及 legacy guided 输出配置。
- 兼容旧 `functions/function_call`、扁平 function 工具定义、对象形式 arguments 和无关厂商签名；缺失工具 ID 仅在可唯一匹配时补齐。
- `extra_body` 中支持的 vLLM 参数会提取；`n` 按输出序列数占用并发容量。legacy best_of 在兼容模式忽略，不冒充执行候选重排。
- 规范化成功的响应带 `X-Budian-Compatibility`；严格模式保留字段检查。实质损坏的数据、歧义工具关联和超出资源限制仍会报错。
- 网关管理 cache_salt、路由/transfer、priority、模板等引擎边界，客户端不能覆盖。

Responses 使用完整 input 转为同一受控 Chat 路径，因此本地决策、429、缓存和 ZDR 规则不会绕过；`store` 始终 false。不提供响应数据库、previous_response_id、后台任务、服务器会话、内置 web_search 或完整 OpenAI 服务能力。不是无条件接受所有第三方扩展。

## 真实输入驱动的转换

```bash
python -m pip install '.[conversion]'
oryn conversion-template --adapter /path/to/adapter --output recipe.json
# 按实际权重填写 recipe，查看 docs/conversion.md
oryn convert --recipe recipe.json --adapter /path/to/adapter --output /path/to/new-checkpoint
```

模板覆盖全部实际张量并绑定基础/adapter 哈希。转换执行显式 FP8 scale 反量化、LoRA/rsLoRA/DoRA、modules_to_save 替换、fused 切片与布局变换；每个 adapter 张量必须被消费。输出支持 BF16/F32、MXFP4（E2M1 + E8M0/32）、MXFP8（E4M3 + E8M0/32）；目标目录原子发布且不覆盖已有文件。

`budian_mx` vLLM 插件按显式 runtime prefix 分配上游 MXFP4 MoE、MXFP8 linear/MoE 和高精度方法；不修改上游源码。未知 layout、未声明 scale、不整除 32、冲突映射直接拒绝。MXFP4 linear 不支持，必须保留高精度或选择 MXFP8；其他卡可重新转换高精度检查点走上游兼容路径。CPU 数值/分发和上游源码接口检查不等于 GPU kernel 已执行。

## 缓存、决策和硬件

默认 ZDR 允许内存前缀 KV，不写请求内容；`data_retention` 显式写请求日志，两者均可写不含请求内容的性能汇总。可用 `--no-kv-retention` 关闭 KV 保留。当前 GPU-only 全局周期默认 600 秒，CPU 池仍使用全局代次；逐会话命中重置的 10＋30 分钟策略层、执行层与 out-of-tree spec 已完成，`session_kv_mode=observe` 可在真实 vLLM 中加载，`enforce` 因缺少 GPU 块归属与 CPU 逐 key 回收而默认拒绝构建。压力监测读取 vLLM KV pool gauge；默认自适应模式收缩准入并优先让原生 LRU 回收，不因单纯高占用反复全清热缓存。reset 要求 HTTP 成功且 success=true，随后轮换会话盐。视觉 UUID 由服务端隔离，禁用 processor 内容缓存；ZDR 空闲时清理 multimodal/encoder 缓存，失败阻止下一次请求。

这不是完整会话 decode 快照；在途长请求可推迟 TTL 清理，不能声称物理显存擦除或操作系统零留痕。OS swap、外接代理/APM 和既有历史日志需由部署环境管理。

OpenJEV 集成已移除；原有配置若选择了 `openjev_06` 会明确报配置错误，不会静默启用其他模型。decider-0.8b 仍是默认关闭、可选的本地进程内决策模块，不调用分类 HTTP API；超时默认放行。其分类范围、偏差与误判尚未在目标场景验收。历史 CPU 实测及局限见 [决策报告](docs/gpu-and-local-decision.md)。

Ada、Blackwell SM100/SM120 和 portable 配置族分别保留；调度值是可调候选，不宣称未经实测的收益。FP8 KV 与权重 MXFP8 独立配置，显式 BF16 KV 使用 bfloat16。视觉/MTP 可配置启用，仍需实际权重支持。

MTP 默认按实际模型结构、权重组和所装 vLLM 能力自动选择，明确不支持或证据不足时保留普通推理；也可显式启用或关闭。启用后默认使用上游自适应验证，可用 `--no-enable-adaptive-verification` 保留固定路径。具体自动识别范围、兼容限制与 CPU 验测见 [MTP 自适应验证](docs/mtp-adaptive-verification.md)；结构检查不代替真实权重、质量或性能验收。

## 审计、构建和恢复

继续开发与 Agent 接手请阅读 [完整交接文档](docs/agent-handoff-2026-11-21.md)：包含最新完成状态、原计划待办、KV 源码调研、测试与恢复步骤；用户提供的 [MTP 性能报告](docs/performance/user-mtp-report-2026-11-13.md)单独标注了来源和对照限制。

当前代码版本 **0.8.0**（以 `pyproject.toml` 为准）：[本轮计划](docs/adaptive-serving-plan.md)、[实现与审查](docs/review-0.6.0.md)、[自适应服务](docs/adaptive-serving.md)、[全部项目文档](docs/README.md)、[完整配置参考](docs/configuration.md) 和 [备份恢复](docs/backup-and-restore.md)。NVFP4 已完成 RTX 5090 首轮加载、吞吐与容量实测（[阶段验收报告](docs/gpu-5090-acceptance-2026-11-22.md)、[交付说明](docs/delivery-2026-11-22.md)），但仍不在发行验收矩阵；MTP 配对、Ultra、VLM 与完整 64K 未验收，现有四组精度验收目标保持不变。

Linux wheel/sdist 构建、仓库外安装验测和原生 vLLM 编译尝试见 [Linux 构建记录](docs/linux-build.md)。CI 同时检查源码与实际安装包；没有 CUDA 工具链时不会声称完成 Blackwell 二进制编译。

```bash
# 有 conversion CPU 依赖时运行完整数值测试
python -m unittest discover -s tests -v
python tools/build.py
# 可重跑的源码审计；报告包含原始扫描结果
python -m pip install '.[audit,conversion]'
python tools/audit.py --output docs/audit-local --upstream /path/to/pinned/vllm
# 性能与配对质量采集，执行时需实际服务和自备语料
oryn-bench --cases /path/to/tokenizer-verified.jsonl
oryn-eval --cases /path/to/quality.jsonl --output quality-report.json
```

见 [全面审计与需求覆盖](docs/review-2026-10-25.md)、[代码审计](docs/audit.md)、[转换格式](docs/conversion.md)、[0.3 交付范围](docs/delivery-0.3.md)。wheel/sdist、Git bundle、完整第三方源码及 SHA256 随交付保存。Python 构建不包含 CUDA 原生二进制编译。0.2 文档与真实 CPU 决策结果保留作历史记录；当前实现与限制以本 README、0.8.0 审查和最新交接文档为准。

## 许可证

自有代码采用 [Apache License 2.0](LICENSE)。[中文参考译文](licenses/Apache-2.0.zh-CN.md) 不替代英文原文。第三方归属、修改说明与原始许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[NOTICE](NOTICE) 和 licenses/；模型权重授权独立核对。

## 版本与修复记录

当前版本为 0.8.0，以下记录开发历史，详细改动可查看仓库提交。

0.8.0：新部署采用独立 systemd 监控，推理退出后仍可查看状态。增加保留环境与模型引用的发布清单、候选最小生成检查、维护窗口切换和失败回退，以及持续 CPU/进程故障验测。说明见 [独立监控与受控发布](docs/releases-and-monitoring.md)及[本轮审查](docs/review-0.8.0.md)。

0.7.0：补齐无人值守部署入口、独立监控恢复、后端连续健康检查恢复及启动配置摘要。面板显示监督阶段、实际上下文和默认配置，支持首次启动选择身份注入；修复模板文件与旧 tokenizer 模板混合判断的问题。部署说明见 [无人值守服务](docs/unattended-service.md)。

0.6.2：提供正确保留 incomplete 的同步/异步 SDK 收尾方法；修复 GPU 烟测遗漏生产 MTP CPU 优化环境设置，增加仅四组、独立进程、首失败停止的 smoke 协调工具。补做云端原始字节 SHA256 与历史恢复验证。[说明](docs/response-client-and-matrix.md)与[剩余项清单](docs/remaining-closure-0.6.2.md)区分软件闭环和仍缺硬件/权重的验收，不修改 SDK 全局协议或宣称 GPU 通过。

0.6.1：按[疑点清单](docs/audit-findings-0.6.1.md)核实后修复 Responses SDK 严格协议、错误和截断状态；有界流解析、分片收集后单次合并及即时释放。新增可重复源码/完整历史恢复工具、制品目录选择、全部 sdist Python 工具字节校验、真实 OpenAI SDK/HTTP 与合成故障回放。[功能验收矩阵](docs/feature-acceptance.md)区分 CPU、源码契约和硬件待测；[操作说明](docs/delivery-verification.md)。这些 Python/CPU 结果不是 GPU 提速或主模型验收。

0.6.0：统一自适应并发/token 预约、有限公平队列、动态 Retry-After、长 prefill 限额、KV/物理资源联动和鉴权数值状态；128K 硬边界不静默截断。新增可逆上游 CPU MTP 单步数学优化与哈希门禁，保留实验 D2H 关闭。修复请求总期限、流中失败标识、Apple 原生超时与图片分配异常清理；保存最近就绪配置并可恢复至新文件。CPU 回放/烟测不代替 GPU 性能、模型质量或 128K 验收。

0.5.0：补齐 Apple MLX-VLM 图片后端；分块 Base64 校验、请求内重复图解码复用、单次 processor 与扩展 token 预算、原生视觉 prefill、图片/帧/像素限制及 ZDR 清理。修复 processor 参数兼容和流式交接取消问题。NVIDIA 图片数量预算同步；未验证 GPU 吞吐或真实视觉质量。

0.4.0：增加 Apple Silicon/MLX 文本后端、平台可选依赖、统一内存预算、取消/清理与进程监控；新增默认关闭、SM120 专用、精确哈希校验和可回退的原生 MTP 置信度 D2H 上游补丁。Apple Metal、私有权重及补丁 GPU 表现未验证。

0.3.12：面向 5090 云实例，去除纯文本请求多余的视觉 ZDR reset，CPU KV 在启动时立即建立资源准入状态，MX 转换误差统计分块以减少 FP64 临时内存；增加 SM120 CUDA 版本计划和受约束编译预检。编码和内核选择顺序不变，不宣称 GPU 加速，NVFP4 仍不参与验测。

0.3.11：Blackwell 推荐顺序为 NVFP4 优先、标准 FP4／MXFP4 回退；预留 NVFP4 原生加载、sidecar 元数据识别及必要 loader 参数，保留原生缩放和打包。NVFP4 不进入测试与验收范围，GPU 验测工具明确排除；原有四组精度、MX 插件、MTP 默认和上游源码不变。

0.3.10：复审全部自有代码，修复 MX 溢出产物发布、其他 FP8 格式缺少缩放时被误转型、重复 serve 覆盖配置、状态/进程清理、错误评测成功、缓存 readiness、非法 Unicode 和 Responses strict 边界；增加可重跑的 1,200 组请求组合检查及三份上游归档校验。见 [本轮报告](docs/review-0.3.10.md)。

0.3.9：全代码审查，修复 vLLM 默认未注册缓存 reset 接口、超大整数请求/配置、验测脚本误导入旧包、动态 MTP 调优候选冲突、构建跳过测试及源码恢复覆盖风险。保留完整上游，未宣称 GPU 提速；见 [完整报告与性能判断](docs/review-0.3.9.md)。

0.3.8：按新目标主力维护 Blackwell，新增 CPU KV 原生卸载、自动容量预算、全局分层周期、压力保护与故障测试。周期策略经用户同意替代逐会话精确计时，见 [方案说明](docs/blackwell-host-kv.md)。

0.3.7：开启 MTP 时默认使用原生自适应验证，提供固定验证关闭选项、V2/完整 CUDA Graph 配置、成本采样上下文、状态与证据绑定。见 [MTP 自适应验证](docs/mtp-adaptive-verification.md)；CPU 检查不等于 GPU/模型验收。

0.3.6：全面代码审计，修复打包权重误转换、服务生命周期、模型配置切换、畸形请求/响应和报告留存问题，补齐转换安装依赖及严格 CPU CI。实际覆盖与尚缺能力见 [本轮报告](docs/review-2026-10-25.md)。

0.3.5：下载前检测 HF／MC 连通性，默认优先 HF、网络不可用时尝试已配置的 MC 镜像；成功后保存下载路径和 HF 固定 commit。主模型仓库和权重路径的默认值改为空字符串，训练完成、真实地址确定后再填写。

0.3.4：项目正式命名为 Oryn AI CLI，Python 分发包为 `oryn-ai-cli`；新增 `oryn`、`oryn-bench`、`oryn-eval` 命令。旧 `budian` 命令、`budian` Python 命名空间、配置路径和 `budian_mx` 量化标识保留，已有模型与配置无需因更名转换。升级和历史说明见 [更名记录](docs/oryn-name.md)。

0.3.3：补齐 Apache-2.0 授权、第三方许可证与中文参考译文，以及 [完整运行说明](docs/getting-started.md)、[授权与私有仓库公开说明](docs/licensing-and-repository.md)。本版仅调整授权、文档和打包元数据，推理实现沿用 0.3.2。

0.3.2：审查并修复 Ada SM89 / RTX Blackwell SM120 专项策略的输入量化标记和预处理权重缓存兼容性问题。其他架构策略保留。这里交付的是架构适配与未验证的调优策略，没有已证明的性能提升。见 [本轮审查](docs/review-0.3.2.md) 和 [官方文档依据与实现](docs/rtx-architecture-optimization.md)。

0.3.0 基础功能：本地 vLLM 推理控制层、显式 FP8/LoRA/MX 转换工具和默认宽容的 OpenAI 协议适配。按本次要求交付**编码、CPU 测试与代码审计**；未做主模型或 GPU 性能验收，不以缺少实机阻塞软件交付。

主模型尚未完成训练，仓库 URL／Repo ID 及权重路径预留为空。不自动替换基座、推断未知 FP8 scales，或照搬其他模型的量化排除表。完整上游 vLLM 源码保持未修改，其他显卡/平台代码保留。

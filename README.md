# Oryn AI CLI

A Budian project, powered by vLLM/CUDA and Apple MLX.

**用更少的资源，理解真实的人，做好真实的事。**

## 当前状态

| 方向 | 状态 |
|---|---|
| 重点模式 | **Ultra**：单请求低延迟 / 多请求吞吐；Standard 保留 |
| 主力硬件 | Blackwell（RTX 5090 / RTX PRO 6000）；Ada 走 INT4；FP8 权重仅保留兼容 |
| 目标组合 | **FP4 / INT4 权重 + FP8 KV**；目标模型为千问 27B MTP，权重尚未训练完成 |
| 5090 首轮 | NVFP4 27B 可加载；8K c18 18/18（5,978 tok/s）；32GB 上下文上限 64000，详见报告 |
| 未验收 | MTP 配对、Ultra、FP8 KV 组合、完整 64K、5090 VLM、session-KV 计数器 |
| Apple Silicon | MLX-LM 文本、MLX-VLM 图片；小模型 CPU 烟测通过，Metal 与真实权重未验收 |

详见[阶段验收报告](docs/gpu-5090-acceptance-2026-11-22.md)、[交付说明](docs/delivery-2026-11-22.md)、[模型路线](docs/next-phase-roadmap.md)、[NVFP4 兼容](docs/nvfp4-compatibility.md)、[Apple Silicon](docs/apple-silicon.md)。

## 项目精神

以更少的资源，理解真实的人，做好真实的事。只取经验、自己判断；诚实不自欺；先观察再行动；完成事，而不是表演流程。完整原则见[项目宪法](docs/constitution.md)。

## 30 秒快速启动

先安装匹配的 CUDA/PyTorch/vLLM，再安装本项目；Oryn 不替换用户的 GPU 工具链。

```bash
python -m pip install .
# 前台运行，使用已合并、带正确量化配置的本地模型
oryn serve /path/to/model --served-model-name budian --max-model-len 32768

# 常用参数沿用 vLLM 习惯
oryn serve /path/to/model --host 0.0.0.0 --port 6006 -tp 1 \
  --dtype bfloat16 --gpu-memory-utilization 0.85 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

首次 serve 会生成 `budian.json` 和 `.budian/api-key`（0600）。OpenAI 客户端使用该密钥与 `http://127.0.0.1:6006/v1`；也可预设 `BUDIAN_API_KEY` 或使用 `--api-key`。前台 Ctrl-C 停止，后台使用 `start` / `status` / `stop`。监控面板默认在 `127.0.0.1:8008`。

`--tool-call-parser` 必须与模板和输出格式一致；未指定时只识别本地模板中的明确标记，不按模型名猜测。

## 主要特性

| 你想做的事 | Oryn 提供什么 |
|---|---|
| 像 vLLM 一样启动 | `oryn serve`；监听、上下文、并发、显存均可配置，也支持后台生命周期 |
| 接入已有客户端 | OpenAI Chat/Responses、Anthropic Messages，处理常见 SDK 字段差异 |
| 使用自己的权重 | 本地或远程仓库、下载前连通性探测、LoRA 映射合并与转换 |
| 选择精度 | 目标组合 FP4／INT4 权重 + FP8 KV；也支持 MXFP4／MXFP8／BF16 显式路径 |
| 消费级 GPU | RTX 4090 INT4；RTX 5090 / RTX PRO 6000 走 FP4 |
| 数据留存 | 默认 ZDR；`data_retention` 才写请求日志，内存 KV 可单独关闭 |
| 本地前置判断 | 可选 decider，不调用分类 API；超时默认放行 |
| 验证优化 | 代码审查、性能与质量采集，已实现／估算／实测分开记录 |

真实主模型的 264K 上下文、视觉、MTP 与 GPU 性能仍需对应权重和环境验收。

## 配置与下载

```bash
oryn config show
oryn config set max_model_len 131072
oryn config set api_compatibility strict
oryn config set retention kv
oryn start
oryn status
oryn stop
```

远程下载默认 `provider=auto`：先探测 HF，再回退 ModelScope；MC 需单独填写仓库、版本和 SHA256 清单。目标模型 URL 当前为空，程序不会猜测仓库或下载替代模型。相对路径以配置文件目录为基准。详见[下载说明](docs/model-download.md)。

`verification_mode=standard` 只检查依赖、GPU、模型/context 与参数兼容性；缺少质量或性能凭证时报告未验证但不阻止启动。`verified` 保留严格指纹与逐张量证据门禁。

## 服务模式与运维

- **Ultra 为重点模式**：按实际并发区分单请求低延迟与多请求吞吐，保留压力收缩和静态回退；目标组合为 FP4／INT4 权重 + FP8 KV。见 [Standard／Ultra](docs/standard-ultra.md)。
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
- MTP 按模型结构、权重组和 vLLM 能力自动选择；hybrid/GDN 模型固定深度，自适应验证默认关闭。见 [MTP 自适应验证](docs/mtp-adaptive-verification.md)。
- OpenJEV 已移除；decider 为可选、默认关闭的进程内模块，超时放行。见[决策报告](docs/gpu-and-local-decision.md)。

## 权重转换

```bash
python -m pip install '.[conversion]'
oryn conversion-template --adapter /path/to/adapter --output recipe.json
oryn convert --recipe recipe.json --adapter /path/to/adapter --output /path/to/new-checkpoint
```

模板覆盖实际张量并绑定基础/adapter 哈希；支持 BF16/F32、MXFP4、MXFP8。`budian_mx` 插件按显式前缀分配上游 kernel，不修改 vLLM 源码。CPU 数值检查不等于 GPU kernel 验收。见[转换说明](docs/conversion.md)。

## 文档、构建与审计

- [全部文档](docs/README.md)｜[交接文档](docs/agent-handoff-2026-11-21.md)｜[配置参考](docs/configuration.md)｜[版本记录](docs/changelog.md)
- [5090 阶段验收](docs/gpu-5090-acceptance-2026-11-22.md)｜[交付说明](docs/delivery-2026-11-22.md)｜[首次 GPU 验收](docs/gpu-acceptance-2026-11-22.md)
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

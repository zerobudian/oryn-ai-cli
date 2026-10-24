# Oryn AI CLI

A Budian project, powered by vLLM. 仓库名称：`oryn-ai-cli`。

0.3.4：项目正式命名为 Oryn AI CLI，Python 分发包为 `oryn-ai-cli`；新增 `oryn`、`oryn-bench`、`oryn-eval` 命令。旧 `budian` 命令、`budian` Python 命名空间、配置路径和 `budian_mx` 量化标识保留，已有模型与配置无需因更名转换。升级和历史说明见 [更名记录](docs/oryn-name.md)。

0.3.3：补齐 Apache-2.0 授权、第三方许可证与中文参考译文，以及 [完整运行说明](docs/getting-started.md)、[授权与私有仓库公开说明](docs/licensing-and-repository.md)。本版仅调整授权、文档和打包元数据，推理实现沿用 0.3.2。

0.3.2：审查并修复 Ada SM89 / RTX Blackwell SM120 专项策略的输入量化标记和预处理权重缓存兼容性问题。其他架构策略保留。这里交付的是架构适配与未验证的调优策略，没有已证明的性能提升。见 [本轮审查](docs/review-0.3.2.md) 和 [官方文档依据与实现](docs/rtx-architecture-optimization.md)。

0.3.0 基础功能：本地 vLLM 推理控制层、显式 FP8/LoRA/MX 转换工具和默认宽容的 OpenAI 协议适配。按本次要求交付**编码、CPU 测试与代码审计**；未做主模型或 GPU 性能验收，不以缺少实机阻塞软件交付。

主模型仓库仍为“待配置”。不自动替换基座、推断未知 FP8 scales，或照搬其他模型的量化排除表。完整上游 vLLM 源码保持未修改，其他显卡/平台代码保留。

## 安装和启动

先在目标机器安装匹配的 CUDA/PyTorch/vLLM，再安装本项目；不由 Budian 自动替换用户 GPU 工具链。

```bash
python -m pip install .
# 前台运行，使用已合并、带正确量化配置的本地模型
oryn serve /path/to/model --served-model-name budian --max-model-len 32768
# 常用参数沿用 vLLM 习惯
oryn serve /path/to/model --host 0.0.0.0 --port 8000 -tp 1 \
  --dtype bfloat16 --gpu-memory-utilization 0.85 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

`--tool-call-parser` 必须与实际模板和输出格式相符；未指定时从本地模板识别明确的 tool/think 标记，不按模型商品名猜测。可用 `--no-enable-auto-tool-choice` 关闭自动工具调用。

首次 serve 自动创建 budian.json，模型路径和参数保存到配置；首次未设置密钥时生成 `.budian/api-key`（0600），仅输出文件路径。OpenAI 客户端使用该文件中的密钥及 `http://127.0.0.1:8000/v1`。也可预先设置 `BUDIAN_API_KEY`，或使用 `--api-key`。前台 Ctrl-C 停止；后台仍支持 `start/status/stop`。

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

## 默认 API 兼容行为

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

默认 ZDR，另有仅 KV、日志+KV；TTL 默认 900 秒、上限 3600 秒，按全局缓存周期排空后清理。压力监测读取 vLLM KV pool gauge，原生驱逐继续负责在途负载。reset 要求 HTTP 成功且 success=true，随后轮换会话盐。视觉 UUID 由服务端隔离，禁用 processor 内容缓存；ZDR 空闲时清理 multimodal/encoder 缓存，失败阻止下一次请求。

这不是完整会话 decode 快照；在途长请求可推迟 TTL 清理，不能声称物理显存擦除或操作系统零留痕。OS swap、外接代理/APM 和既有历史日志需由部署环境管理。

OpenJev-0.6B / decider-0.8b 是可关闭的本地进程内决策模块，不调用分类 HTTP API。及时结果按判定执行；未完成/超时默认放行，丢弃迟到结果，限制后台执行槽位。模型故障单独报错；主推理超时仍返回 504。CPU 实测、已知误判和时延见 [决策报告](docs/gpu-and-local-decision.md)。

Ada、Blackwell SM100/SM120 和 portable 配置族分别保留；调度值是可调候选，不宣称未经实测的收益。FP8 KV 与权重 MXFP8 独立配置，显式 BF16 KV 使用 bfloat16。视觉/MTP 可配置启用，仍需实际权重支持。

## 审计、构建和恢复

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

见 [代码审计](docs/audit.md)、[转换格式](docs/conversion.md)、[0.3 交付范围](docs/delivery-0.3.md)。wheel/sdist、Git bundle、完整第三方源码及 SHA256 随交付保存。Python 构建不包含 CUDA 原生二进制编译。0.2 文档与真实 CPU 决策结果保留作历史记录；新版本默认与功能以本 README 和 0.3 报告为准。

## 许可证

自有代码采用 [Apache License 2.0](LICENSE)。[中文参考译文](licenses/Apache-2.0.zh-CN.md) 不替代英文原文。第三方归属、修改说明与原始许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[NOTICE](NOTICE) 和 licenses/；模型权重授权独立核对。

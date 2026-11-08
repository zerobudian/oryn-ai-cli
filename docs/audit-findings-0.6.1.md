# 0.6.1 交付闭环疑点清单

基线：main `232855e3d99042f6d2ffea4e400b9132083369c6`，0.6.0。先记录疑点，再用复现决定修复范围；状态不能把未测项写成通过。此文件随证据更新，最终结果以 PR/main CI 和交付回执为准。

## 计划与验收

1. 保存本地计划检查点、修改前完整历史云备份；保持原始模型来源为空、ZDR 与硬件验收边界。
2. 审查恢复/安装、真实客户端兼容、生命周期与既有优化回退；每个疑点记录位置、证据、结论和测试。
3. 集中修复已确认问题，提供可重复的恢复验收入口和需求—入口—后端—测试矩阵；不能为填满清单强改 kernel。
4. 执行适用 CPU 回归、Ruff/Bandit、固定上游契约、真实 tiny 文本/视觉 CPU、隔离包安装与备份恢复；基准只报告实际可测范围。
5. Python wheel/sdist、简明审查报告、PR CI、合并 main 与 exact-commit CI；完整源码 ZIP、Git bundle、SHA256 和 Drive 回执。

## 疑点登记

| ID | 类别/状态 | 位置与疑点 | 验证/处置计划 |
|---|---|---|---|
| D01 | 已复现 / 已修复 | `tools/validate_installed.py` 仅查 `dist/`，源码交付包的安装包位于 `delivery/<version>/`；直接恢复后验收失败 | 增加明确制品目录/安全默认发现，真实恢复后不手工复制运行 |
| D02 | 已确认验收缺口 / 已补齐 | sdist 验收只比对部分工具，可能漏掉恢复/验收入口或清单 | 检查 MANIFEST 与包内容；为实际遗漏补打包与字节比对 |
| D03 | 已增加真实 SDK 回归 | Chat/Responses 的模拟协议测试未必覆盖真实 OpenAI SDK 的流式与错误处理 | 核对现有测试，以真实 SDK 通过本地 ASGI/HTTP 执行支持范围；不冒充真实模型 |
| D04 | 回放通过 / 未复现新泄漏 | 多次取消、慢写、后端失败及恢复是否产生残留 slot/连接/任务 | 以有界可重复故障轨迹、前后账本和资源检查验证；确认缺陷才修复 |
| D05 | 已实现恢复检查 | ZIP/bundle 的人工恢复步骤未形成可重复一键检查 | 复用现有工具，校验目录/哈希/主分支与上游归档，输出无凭证机器报告 |
| D06 | 已汇总证据矩阵 | 逐项需求和 CPU/源码契约/硬件待测证据分散在不同版本文档 | 汇总功能验收矩阵，明确未实现、复用上游、代码通过与硬件未验 |
| D07 | 已复现 / 已修复 | 真实 OpenAI SDK 3.46.0 严格校验 Responses 抛 `APIResponseValidationError`：缺 tool_choice/tools/usage.input_tokens_details.cache_write_tokens；parallel_tool_calls 无条件 true | 按真实后端请求返回协议元数据，补充兼容计数字段，真实 SDK/Pydantic 检查 |
| D08 | 已确认 / 已修复 | `responses.sse_data` 对没有换行的上游字节无限累积且反复复制 | 单行 8MiB 界限、增量 bytearray；超限明确错误并保持清理；分片与大块回归 |
| D09 | 已确认 / 已修复 | Responses error SSE 采用 Chat 的嵌套 error，缺少 Responses SDK schema 必需的顶层 message | Responses 专用 error 字段，真实 SDK 校验错误事件，不伪造 completed |
| D10 | 已复现 / 已修复 | SDK 严格校验还要求 text delta/done 的 logprobs；桥接未提供 logprobs 却忽略 include 请求 | 无请求时输出空协议列表；显式富化/logprobs 请求准确拒绝，Chat 原生路径不变 |
| D11 | 上游 SDK 限制 / 保留正确协议 | OpenAI 3.46.0 get_final_response 仅接收 completed；incomplete 会抛 RuntimeError | 用真实 SDK 的事件迭代验证 incomplete；不把截断伪造为 completed |
| D12 | 交付保护 / 已实现 | 完整历史备份不能由 shallow checkout 冒充 | 生成器拒绝浅仓库，CI fetch-depth=0；恢复 SHA、Git fsck 与源码逐字节对照 |
| D13 | 已确认 / 已修复 | length 时 Responses 总状态 incomplete，但输出 item 仍写 completed，部分工具参数可能被误当完整 | 总状态与 item 同步 incomplete，真实 SDK 流式/非流式回归 |
| D14 | 已确认 / 已修复 | Responses 桥把内部明确的 SSE 504 改成 502 | 只透传已知 502/503/504 数值码，固定脱敏消息，不复制私有诊断 |
| D15 | 已复现 / 已修复 | Responses input_image 的顶层 detail 在转成 Chat image_url 时未移动，后端收到错误层级，可能忽略用户指定细节 | SDK 同一 PNG 的 Chat/Responses URL/detail 一致，冲突值 400 且不执行后端；fixture 不证明视觉质量 |

## 固定边界

无 GPU、Apple Silicon、nvcc 与实际 Oryn 权重，不宣称 CUDA/Metal、128K 质量、MTP 加速或模型吞吐通过。NVIDIA 矩阵仅 FP8/MXFP4 权重 × BF16/FP8 KV；NVFP4 兼容预留，不扩入验收。现有实验 SM120 D2H kernel 相关补丁保持默认关闭。新的疑点不能预先定性为 bug，也不承诺未知缺陷全部消除。

## 结案依据

- D01/D02/D05/D12：`test_delivery.py` 的实际 Git/ZIP fixture、制品目录与篡改拒绝；最终完整仓库恢复和包安装结果绑定本轮回执。sdist 全部 Python 工具逐字节检查，不再只查三个工具。原始 vLLM/OpenJev/Decider 归档与原许可证保持原样。
- D03/D07/D09/D10/D13/D14：真实 OpenAI 3.46.0 严格类型校验、Responses 高层流累积、函数调用、HTTP socket/未结束原生 fixture 的关闭、401/429/损坏流，以及单独的截断/过滤/超时码回归。后端是明确的合成 fixture，不是实际模型。
- D04：50 轮故障回放，455 个分类结果，末尾预约归零、待处理任务 1→1、ZDR 文件 0。内存样本有缓存/统计增长，不能由此宣称多小时不泄漏；原生 GPU 任务恢复仍待硬件验证。
- D08：单行与累计文本/参数 8MiB 限制、超限 error 与关闭源测试；分片后单次 join，并在序列化前 clear，避免保留一份重复片段。CPU 对照保留原始样本，不推广为模型/GPU 加速。
- D06/D11：见 [功能验收矩阵](feature-acceptance.md) 和 [恢复操作](delivery-verification.md)。SDK get_final_response 的 incomplete 限制保留为已知外部边界，不发错误 completed 来迁就客户端。
- D15：真实 SDK + PNG fixture 先复现 detail 丢失，再验证 Chat/Responses 同值、冲突拒绝与状态不含图片内容；仅证明传输/归一化，不证明模型视觉计算。

本轮没有修改权重转换、kernel 选择、CUDA 策略、host KV 或原有 MTP 数学补丁。已确认缺陷已修复，未发现/未知缺陷不被假定消失；最终 CPU/CI、构建与恢复证据见 [审查报告](review-0.6.1.md) 和交付回执。

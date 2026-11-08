# 0.6.1 疑点核实、协议修复与交付闭环审查

基线 main `232855e3d99042f6d2ffea4e400b9132083369c6`。先以 `12d374f` 提交计划/初始疑点、保存本地标签和完整历史 Drive 备份，再修改代码。15 项疑点的复现、处置与保留边界见 [清单](audit-findings-0.6.1.md)，逐项功能入口与证据见 [验收矩阵](feature-acceptance.md)。本轮为工程审查，不是独立认证，也不承诺未知缺陷全被消除。

## 实质改动

- 真实 OpenAI SDK 3.46.0 严格校验发现并修复 Responses 必需字段、错误事件 schema、并行工具参数回显。缺失 cache_write_tokens 补零仅为协议兼容，不是物理 KV 统计。
- 长度截断/内容过滤返回 incomplete，内部消息/工具项保持一致；未知终止原因明确失败；内部 SSE 504 保留脱敏错误码，不统一误报 502。
- SDK 图片请求复现并修复 Responses input_image.detail 的层级迁移；同一 PNG 的 Chat/Responses URL/detail 等价，冲突值在后端执行前拒绝；不是实际模型视觉评估。
- Responses 单行和累计文本/参数均有 8MiB 保护；片段收集后一次合并，序列化前清空片段。`responses_fragment_buffering=false` 恢复旧累加策略，协议修复和大小保护继续有效，固定 ID 测试要求事件字节一致。显式请求未支持的 include/logprobs 在执行前拒绝，Chat 原生日志概率路径不变。
- 交付恢复工具验证 ZIP/manifest/文件哈希、完整 Git bundle、目标 commit、fsck、Git 与 ZIP 全树一致和三份原始上游归档。新目录发布、拒绝篡改/路径穿越/浅历史；安装工具能选 `delivery/<version>/` 或显式目录，sdist 全部 Python 工具核对字节。

没有修改 GPU kernel、模型权重格式、转换数学、CUDA 策略、host KV 或原有 MTP CPU 数学/实验 D2H 补丁。其他 GPU/平台路径保留，实验 D2H 默认仍关闭。新的协议 CPU 优化不伪装成上游 kernel 优化。

## CPU 实测范围

对完整 Python Responses 转换进行 5 轮交替顺序比较，基线文件来自上述实际 main；包含 JSON 解析/事件序列化。原始全部 wall/CPU 样本、源 SHA 和独立 tracemalloc 见 `audit-0.6.1/responses-benchmark.json`。

| 合成输入 | 历史 0.6.0 CPU 中位数 | 当前关闭分片合并 | 当前开启 |
|---|---:|---:|---:|
| 256 × 32B 文本片段 | 4.03 ms | 4.08 ms | 3.91 ms |
| 4096 × 128B 文本片段 | 84.06 ms | 89.80 ms | 46.80 ms |
| 8192 × 128B 文本片段 | 284.01 ms | 261.22 ms | 91.68 ms |
| 4096 × 128B 工具参数片段 | 81.82 ms | 99.87 ms | 52.21 ms |

最终文本/参数 SHA 相同，当前开关两种事件的字节一致另有回归。1MiB 文本的 tracemalloc 峰值约 4.46MB，三条路径接近；早期保留片段至序列化的候选额外占内存，未采用。短流差异很小；这些是特定输入上的 CPU 桥接耗时，不是模型推理速度、TTFT/TPOT 或 GPU 吞吐结论。

## 检查与交付证据

全部自有 Python 模块/工具/测试共 95 个文件记录 SHA，变更路径人工检查；原始 vLLM 8,410 个普通文件逐一核对无变化。Bandit 原始 LOW/MEDIUM 保留，依既有 [告警处置](audit.md) 人工复核，无 HIGH，没有用 nosec 隐藏结果。新增工具用参数列表调用 Git，不执行 manifest 中的命令；可信 SHA 来自外部回执，manifest 不冒充签名。

真实库随机 tiny 文本 CPU 5 项、视觉 CPU 8 项通过；SDK 真实 schema/高层流与真实本地 HTTP socket 测试，后端是明确的合成 fixture。故障回放包含成功、HTTP 503/502、损坏流、排队/运行取消、超时和恢复；按原始计数报告，不把“有错误响应”称为推理成功，也不由有限回放推断多小时无泄漏。

最终严格 CPU 回归计数、1,200 个边界组合、15 项上游契约、隔离包安装、恢复演练、PR 与 exact main CI 的结果以原始 JSON 和本轮交付回执绑定。首次误选缺少 torch 的扫描环境被严格审计判失败/跳过；后续使用完整 CPU 数值依赖环境执行，没有把跳过项算通过。

冻结代码的本地完整回归 **277 项，零失败、零错误、零跳过**；1,200 组边界检查与 15 项固定上游契约通过。隔离安装包 **33 项检查、38 个模块字节一致**。另完成 500 轮、4,550 个分类终止结果的故障回放（含成功、失败、取消与超时，另有预热请求），实际约 67 秒，任务数 1→1、预约归零、ZDR 文件 0；不能称为多小时压测。tracemalloc 当前内存从预热后的约 589KB 到约 688KB，保留原始增长事实，不宣称零增长。

Python wheel/sdist 仅为 Python 分发物，不含主模型/CUDA 原生二进制。备份包含原始源码归档和历史；Drive 名称、大小、目录读回核对，不把它叫作云端下载字节 SHA 复核。当前发行包与最终 main 的精确提交分别记录，避免把生成包前的代码提交和最终 merge commit 混为一谈。

## 保留限制

未拿到 Oryn 权重，GPU、Apple Metal、nvcc 不可用，未验收 128K 质量/实际并发、四组权重/KV、MTP 收益或 CUDA/Metal 编译执行。NVFP4 仍排除在测试矩阵之外。OpenAI SDK 的 get_final_response 对 incomplete 的限制照实保留，应迭代正确的 incomplete 事件。原生 allocator/offload 的 GPU 行为仍是硬件待验收项，没有新增不存在的逐会话驱逐/热切换接口。

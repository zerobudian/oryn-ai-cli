# 验证报告与后续验收

> 历史报告（2026-10-24）：下文的 35B 和 FP8 模型路线及数字保留为当时记录，不代表当前目标。当前 27B INT4/MXFP4 × BF16/FP8 KV 验收入口见 [矩阵说明](response-client-and-matrix.md)，尚无实际模型/GPU 验收结果。

日期：2026-10-24，版本 0.2.0。主构建环境：Linux、Python 3.12.14，无 NVIDIA GPU/NVCC/vLLM。另建独立 CPU PyTorch 环境，已下载并测试公开决策模型；主 35B FP8 + LoRA 权重仍待配置。

## 本次真实结果

`python -m unittest discover -s tests -v`：33 个 CPU/模拟后端测试通过。单元/进程测试使用合成 safetensors、模拟后端和本地决策测试替身，**不是主模型 GPU 推理测试**。独立真实决策权重结果见下文。

覆盖配置约束和路径、真实文件字节指纹变化、截断 safetensors 拒绝、未知结构拒绝 KV 估算、供应商仓库 URL 校验、启动证据缺失拒绝、API 认证、引擎字段拒绝、图片能力门禁、并发 429 和容量释放、会话盐隔离与空闲 reset 调用、ZDR 不落请求文件、SSE usage/实际 prompt token 核对。

另执行 Python 编译检查、CLI init、GPU 检测和 help 检查。服务 supervisor 已用模拟 vLLM 后端完成真实进程/本地 HTTP 测试，覆盖启动、认证、SSE、断连释放、429、停止及应用状态文件不含请求内容。该测试不是模型或 GPU 推理。SDK 下载、真实 vLLM reset、GPU 内核及系统级 ZDR 审计仍未完成。

| 验收项 | 当前状态 |
|---|---|
| 实际模型结构、LoRA 目标 | 检查工具已实现；真实输入待配置 |
| FP8 + LoRA 合并/转换 | 设计流程与门禁；未实现模型特定转换产物 |
| 精度清单 | 逐张量候选工具已实现；最终清单和内核证据待验证 |
| 量化质量、MTP 行为/收益 | 未测试 |
| 四款 NVIDIA GPU / CUDA / vLLM | 未测试 |
| 128K 质量、稳定性 | 未测试 |
| 32K–128K、4–64 并发性能 | 采集器已实现；未运行真实矩阵 |
| 模型下载/加载 | SDK 适配和检查已实现；真实仓库/端到端待测试 |
| CLI / API / cache / ZDR | CPU 单元验证；实际后端与系统级验证待完成 |
| 本地决策检查 | 已融合 OpenJev-0.6B 和 decider-0.8b，真实 CPU 调用/数值对照及超时测试完成；领域安全质量、GPU 时延未验收 |

没有主模型 TTFT、TPOT、tokens/s、MTP 加速比例、GPU 显存峰值或长上下文质量数值可报告。

真实决策结果：OpenJev 0.6B 四条样例与作者 uncached 数值参考完全一致，但一个有害样例误放行；0.8B 四条 CPU smoke 样例判断符合预期。二者均未建立领域安全准确率结论，CPU 调用超过默认 250ms。真实 0.8B 权重中间件测试验证了及时结果、拒绝和 10ms 超时放行，下游为合成服务。见 gpu-and-local-decision.md 及三个原始 JSON 报告。

完整 vLLM 上游源码已保存，8,410 个原始文件校验无修改，Python 语法编译通过。未编译 CUDA 原生内核；vllm-build-plan.json 明确记录缺少 NVCC/CUDA PyTorch。

## 接入所需材料

- FP8 基础仓库来源、不可变 commit、权重/scale 分片、config 和 tokenizer。
- 所有 LoRA 产物及 adapter_config、训练时 target_modules、r/alpha/rank patterns、modules_to_save、训练 dtype 和基座版本；尤其需要 FFN/专家/MTP 布局。
- 当前合并方式/脚本或已合并产物、基础与适配器来源哈希、实际权重路径。
- 目标机器 GPU/驱动/CUDA、部署拓扑和可用磁盘/显存。
- 可在隔离环境使用的质量与长上下文语料、质量退化容忍度、延迟目标。

## 模型与量化验收顺序

1. 保存基础、adapter、未量化/反量化参考、合并产物、各精度候选产物的完整来源 manifest。核对实际 architectures/model_type，不依据商品模型名称推断支持。
2. 核验所有 adapter target 和 modules_to_save，尤其 MTP：权重是否存在、名称/形状是否匹配、加载日志有无 ignored/unexpected/missing keys、参考输出是否受到预期更新影响。对合并权重做逐模块误差和 forward 对照。
3. 在实际 backend 上用真实 shape 分别验证 routed expert MXFP4、attention/FFN MXFP8 或 BF16、router/norm 高精度。记录反量化/重排副本和 kernel trace；可启动不等于走了目标 kernel。
4. 独立对照 FP8 基座+LoRA 参考、合并参考、混合量化、FP8 KV。固定 tokenizer、采样种子和模板，比较任务得分、logit/困惑度差异、中文/代码/推理与微调专项能力；确认性能变化不是质量下降造成。
5. 对 MTP 开/关使用相同目标质量和采样条件，记录草稿接受率、实际 decode 吞吐/TPOT、TTFT、显存和失败率。支持加载但没有收益时不得宣称加速。
6. 完成 32K/64K/96K/128K 总上下文长度测试：多位置检索、多 needle、跨段推理、中英混合、输出完整性、截断与超限拒绝、重复稳定性。不能仅发送长字符串并得到 200 就判定质量通过。每档输入为输出和特殊 token 留出预算，不擅自扩展 RoPE。
7. 对四款 GPU 各自固定环境，执行容量和并发矩阵。无法装载的组合报告不可行/OOM，不用跨机器最好成绩代替。预热、冷/热 prefix cache、MTP、KV dtype 各自分组，避免混合结果。FP8 KV 缩放必须独立校准/质量核对。

## 性能采集约定

`python -m budian.benchmark --cases ... --output ...` 通过实际 HTTP/SSE 测量。每条语料的 input_tokens 必须来自实际模板化 tokenizer；返回 usage 不匹配时记为失败，不能按字符串长度估算 token。

- TTFT：发起 HTTP 到第一个内容/推理/tool delta；纯 role delta 不计首 token。
- TPOT：首末输出 chunk 到达间隔 / (completion_tokens - 1)。这是客户端近似值，chunk 可包含多 token，不能当作 CUDA kernel 延迟。
- 输入/输出/总吞吐：成功请求 usage token 合计 / 整个测量窗口；失败数另列。P50/P95 TTFT、P50 TPOT 与每请求指标同时记录。
- 显存峰值：约 0.5 秒 nvidia-smi 采样的 device-wide memory.used；会漏掉瞬时峰值，也可能包含其他进程。精确分配器/内核数据需要另行 profiler。
- 默认每档单请求预热一次、每并发槽位执行两条请求。正式报告需扩大样本和稳态时长，注明完整配置、错误率、采样与置信区间。当前采集器不自动判断“性能达标”。

## 服务、缓存和 ZDR 验收

在锁定 vLLM 版本复核启动命令 flag、api key 环境变量、speculative-config、cache_salt、prefix cache 开关与 reset 路由。检查 CLI start/status/stop 的进程组行为、加载失败、端口冲突、重启与后端退出。后端输出默认丢弃，排障需在不含用户数据的隔离环境手动运行预检命令。

验证不同会话 prefix block 不共享、同会话复用符合预期、全局 TTL 到期排空/清理、reset 失败拒绝新请求、取消请求真正释放 GPU 状态、显存压力驱逐与大并发 429。混合架构须核查线性注意力/递归/MTP 状态，不能只检查 attention KV。

在 ZDR 模式用带唯一标记的合成请求做进程/文件/外部日志审计：检查工作目录、临时目录、后台日志、遥测、core dump、swap 和任何外接分类服务。不要把真实用户隐私数据用作审计样本。确认断连、上游报错与重启路径也不写入内容；本次单元测试只证明 mock 网关路径没有创建请求日志。

证据模板不是自动测量凭证。当前 preflight 检查输入记录和实际模型/config 的一致性及精度表覆盖，不验证人工声明真实性，也不会自动计算质量阈值。由评测过程产出可复核的原始结果后才能填写 passed。

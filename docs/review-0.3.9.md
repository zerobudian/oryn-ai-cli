# 全代码审查与 Blackwell 优化核对（0.3.9）

基线：main `4de1fad533b96f28dcc1a7c7a599da196a05caa0`，0.3.8。本轮审查项目全部自有 Python 源码、测试和工具，并检查构建、CI、示例配置、关键运行文档与第三方归档。属于项目内部审查，不是独立安全认证，也不保证不存在遗漏。

结论：项目具有可保留的推理控制层与模型适配代码，但此前缓存重置接口接入存在实际缺陷，不能以旧 mock 测试通过声称接入完整。本轮修复后可提交代码审查；没有真实模型/GPU，不能据此签发生产稳定性或加速验收。

## 发现及修复，按影响排序

| 严重度 | 基线问题 | 修复和验证 |
|---|---|---|
| P1 | 固定 vLLM 默认不注册 reset_prefix_cache/reset_mm_cache/reset_encoder_cache；网关到期清理会得到 404，保留模式持续阻止准入，ZDR 视觉清理也受影响 | 新增后端私有鉴权、仅三个缓存操作的 BackendCacheMiddleware，复用上游处理函数；supervisor 强制开发模式关闭，不为修复缓存而开启整个开发 RPC 集合。实际保存的上游处理函数通过 CPU 集成验证，覆盖 false、重试、成功轮盐和 external 参数 |
| P2 | 超大合法 JSON 整数传入采样参数时，math.isfinite 的浮点转换溢出，Chat/Completions/Responses 返回 500；配置也可能出现 traceback | 有界请求参数先做数值范围检查；配置有限数判断捕获整数转换溢出；四个采样参数、三个接口、正负超大整数均回归，配置非法更新仍不写盘 |
| P2 | 四个模型验测脚本未把当前 checkout 放在导入路径首位，可能测到旧安装包 | 统一优先当前源码；在仓库外放置故意报错的旧包，以子进程执行四个脚本的 help，确认不误导入。此项检查不运行模型 |
| P2 | adaptive MTP 要求 CUDA Graph，但 tuning-grid 仍生成 enforce_eager=true 候选 | 该模式下不生成 eager 对照，不偷偷关闭 MTP；逐个构造候选并检查配置合法性，固定 MTP 保留 eager 对照 |
| P2 | tools/build.py 直接调用 unittest，数值测试被跳过也能继续构建 | 构建统一调用严格 runner，空集、skip、expected failure 不能通过；统计保存在 dist/build-tests.json。runner 的真实隔离测试继续通过 |
| P2 | 源码备份恢复工具使用固定 .restoring 名称，创建失败后的 finally 会删除同名既存文件；发布竞态也可能覆盖后来出现的输出 | 改用自己创建的唯一临时文件，os.link 原子禁止覆盖发布；真实文件测试覆盖同名临时文件保留、重复恢复和并发输出竞态 |
| P3 | 架构文档仍把 Ada 专项选择写成默认；“每最多 5 秒监测”忽略探测与 reset 耗时 | 页面醒目标明当前 Blackwell 维护目标及 Ada 历史状态；修正轮询间隔与实际完成时间的区别 |

P1/P2 指本轮已修复问题的影响，不是第三方漏洞编号。未删除上游平台、Kernel 或模型实现。

## 覆盖范围和证据

最终文件及 SHA256 清单见 [review-inventory.json](audit-0.3.9/review-inventory.json)。本轮自有代码范围是 budian/ 下全部模块、tools/ 下全部 Python 工具和 tests/ 下全部测试；旧 delivery 包和历史审计输出为不可追改的历史交付，不当作当前执行代码。

| 审查区域 | 核查内容 |
|---|---|
| config/cli/repository/hardware/model | 参数类型、保存失败原子性、来源切换、HF 优先/MC 独立校验、真实容量、safetensors 索引/偏移和内容指纹 |
| conversion/vllm_plugin/vllm_quant | FP8 scale 必须显式、完整 adapter 消费、MX 编码/布局、原子发布、精度与 runtime prefix、独立 KV 方法 |
| optimization/rtx_policy/rtx_kernels/rtx_vllm_linear/speculation | 精确架构 gate、非目标基线、手动覆盖、加载生命周期、输入量化标记、预处理缓存隔离、原生 AV 与 graph 配置 |
| runtime/worker/gateway/backend_cache/host_kv | 进程身份与清理、后端私有鉴权、并发计费、取消释放、缓存周期/压力/失败、私有 reset 路由、ZDR 和视觉清理 |
| compatibility/protocol/responses | 工具格式、歧义拒绝、引擎字段保护、实际模板、无状态桥接、SSE 中断/终止和使用量检查 |
| local_safety/openjev06/decision_models | 本地加载/来源、上下文完整性、超时默认放行、迟到结果、后台槽位及模型错误区分 |
| benchmark/evaluation/tools/CI/package | 测量口径、失败不计性能、内容不落报告、严格测试、当前源码导入、包内容与上游接口契约 |

- **141 项 CPU 测试通过，零跳过**；见 [统计](audit-0.3.9/tests-summary.json) 和 [原始结果](audit-0.3.9/tests.txt)。进程/socket 测试使用明确标注的模拟 vLLM 后端。
- 字节码编译、Ruff F/E9、11 项固定上游源码契约通过，见 [summary.json](audit-0.3.9/summary.json)。
- 原生 AV 的 3 组 CPU 数学检查通过，见 [adaptive-cpu.json](audit-0.3.9/adaptive-cpu.json)。
- 新增 3 组缓存处理函数 CPU 集成检查通过，见 [cache-cpu.json](audit-0.3.9/cache-cpu.json)。只移除路由装饰器，执行保存源码中的原始函数体；引擎为合成对象，没有缓存张量。
- Bandit 原始告警见 [bandit.json](audit-0.3.9/bandit.json)：无 HIGH。固定 argv 子进程、本地只读 shm 容量查询、本地模型加载等逐项处置沿用 [audit.md](audit.md)，没有屏蔽告警。
- 固定 vLLM **8,410 个原始常规文件未修改或缺失**；见 [vllm-integrity.json](audit-0.3.9/vllm-integrity.json)。检查所有原始文件完整性不等于逐行审计 vLLM 全部算法。
- Python wheel/sdist 构建并独立安装，23 项检查通过，全部 27 个安装模块逐字节匹配当前源码；证据另存 delivery/0.3.9 及 audit-0.3.9/package-smoke.json。不是 CUDA 原生编译产物。

## 按总纲，实际精简了什么

没有裁剪 vLLM 核心，也没有删除其他显卡、ROCm 或 CPU 的原始代码。变化是项目默认维护范围与配置策略：Blackwell 为主；Ada auto 使用 portable；项目发行模型版本目标为 FP8/FP4，不再发行完整 BF16 模型版。BF16 敏感张量、激活、LoRA 合并与 KV 的数学路径仍保留。

这是减少特定部署的配置负担，不是证明 vLLM 二进制更小、启动更快或依赖更少。项目没有完成自动联合优化所有精度、KV、上下文与并发的求解器。

## 实际优化及生效条件

| 改动 | 生效条件与性质 |
|---|---|
| chunked prefill、token batch 与 CUDA Graph 大小 | 根据真实显存、上下文、并发、MTP 选择候选配置。它们是启发式起点，可能优于也可能劣于原生默认 |
| SM120 MXFP4 MoE 选择 | 仅 budian_mx 且自动 backend，探测已有 b12x BF16 activation、FlashInfer CUTLASS BF16 activation、Marlin；不写新 CUDA Kernel，W4A16 不能直接等同 FP4×FP4 原生运算 |
| SM120 MXFP8 Linear 选择 | 仅 budian_mx，优先 b12x/FlashInfer CUTLASS/Marlin；遵守设备、依赖、形状、禁用和融合要求。不同 backend 的输入精度/内部数学不完全相同，须质量对照 |
| MTP 动态验证 | 显式开启 MTP 后默认使用原生 vLLM AV，要求兼容 MTP 权重/V2/Graph；不是复制 DeepSeek 的专用模型 Kernel |
| CPU KV | 默认关闭，显式配置后启用原生固定容量 offload 池及全局回收/压力准入。增加可保留前缀的空间；PCIe 回迁、周期清理和 drain 都有成本 |
| API/服务管理 | 降低重复配置、常见协议错误、失控并发和清理失败风险；增加的管理层不是纯推理加速器 |

普通官方 FP8 或其他量化仓库不会自动进入 budian_mx 专项 Kernel 选择。模型究竟采用 MXFP4、NVFP4 或其他 FP4 packing，必须由最终 QAT 产物确认。本项目不能把一种格式改名为另一种格式后加载。

## Blackwell 前后性能判断

当前没有可引用的百分比、tokens/s 或倍数。必须分开比较：

1. **相同 FP8 权重、KV/MTP 和相同负载，对原生 vLLM**：差异主要是候选调度和管理开销，不保证更快。
2. **相同 budian_mx 检查点，专项选择开/关**：可能选到不同 Kernel，也可能和上游相同；收益可为正、为零或负，需要看实际选中记录与基准。
3. **FP8 与 FP4 权重**：理想权重值位宽从 8 到 4，比值为 2，但全模型还有 scales、高精度层、激活与 KV；这既不是总显存减半保证，也不是端到端两倍速度估计。
4. **固定与动态 MTP**：取决于真实接受率、draft 开销、验证成本和并发。低接受率或小 draft 上限可能几乎无收益。
5. **GPU KV 与 GPU＋RAM**：热前缀回载有机会比重新 prefill 省时；冷缓存回迁可能增加 TTFT；Decode 吞吐不保证增加。全局周期会丢失部分命中。

对 35B A3B MoE，A3B 是每 token 激活规模，不能拿它估算全部权重和 KV 常驻容量。单卡 5090 32GB 比 PRO 6000 更受预算约束，但当前不能承诺任一设备可承载特定数量的 128K 会话。

## 尚未完成或不能由本轮证明的部分

- 真实模型/adapter 尚未提供：最终逐模块精度表、语义正确的合并配方、QAT 格式、视觉与 MTP 覆盖未确认。
- recommend 仍是普通 full-attention 单卡粗估，不具备混合状态模型、TP 分片、所有精度/并发联合推荐。
- GPU→CPU→GPU 的真实正确性、混合 attention/SSM 状态覆盖、异步搬运、长时间资源竞争未验证。全局代次代替逐会话精确 TTL 是已经说明的简化方案；逻辑 reset 不归还预分配固定池，也不保证物理擦除。
- 监测不是显存硬配额；进程外抢占和轮询间隙仍可能 OOM。健康接口也不是所有缓存维护成功状态的完整指标。
- 接入依赖内部 vLLM 接口。CPU 契约只绑定保存版本，不保证任意后来安装的 vLLM、B12X、FlashInfer 组合；仍需固定部署工具链并做真实 import/forward。standard 模式不是生产认证，verified 的人工 evidence 也不是独立证明。
- Responses 是经过兼容规范化的无状态子集，strict 校验转换后的 Chat 对象，不提供原始 Responses 全字段白名单；不是全量 OpenAI 协议支持。
- OpenJev/decider 的 CPU 数值与少量样例不建立安全分类准确率或低延迟验收，超时放行按用户指定策略保留。
- 四组 FP8/FP4 权重 × BF16/FP8 KV 的质量、128K、视觉、原生/动态 MTP 与真实负载性能仍待权重/GPU。本轮未执行 CUDA 原生编译、GPU 调用或性能测试。

这些边界与总纲的诚实要求一致：保留有用工作，修复实际错误，用证据说明软件完成度，不把候选参数或 CPU 替身称为模型加速结果。

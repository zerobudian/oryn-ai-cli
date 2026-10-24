# 0.3.0 编码与审计交付

范围依据用户最新指示：完成编码和审计，不要求本轮真实私有权重/GPU 环境验收。

新增：显式 FP8 反量化与 LoRA/DoRA/rsLoRA、modules_to_save、fused 切片/专家布局转换；MXFP4/MXFP8/BF16/F32 输出；标准 vLLM 插件；配对质量采集器；源码接口与安全扫描工具。

默认易用性：compatible API 规范化、legacy/flat tools、缺失 ID 唯一关联、对象 arguments、非关键未知字段忽略、无状态 Responses 文本/工具 SSE；budian serve 前台入口和常用 vLLM 参数；自动配置/私有密钥；standard 预检不要求人工性能验收凭证，verified 可选严格门禁。

修复：非法 JSON 字段引发 500、缓存 reset HTTP 200 false、过期 salt、视觉 UUID 和缓存清理、日志链接/权限、多输出序列计数、模型进程组退出及旧卡决策 dtype。兼容性不绕过引擎边界，不猜测歧义 tool result。

原需求覆盖：

| 原需求 | 代码入口 | 本轮交付结论 |
|---|---|---|
| 模型/LoRA/合并 | model.py、conversion.py | 显式配置通路、哈希绑定、全 adapter 消费检查和数值测试 |
| MX 混合精度 | conversion.py、vllm_quant.py | 真实编码/解码、精度分组、上游方法派发；GPU 未执行 |
| 四卡与其他显卡 | hardware.py、optimization.py、tools/vllm_build.py | 架构配置/手动覆盖、构建工具、portable/高精度路径；无实测收益声明 |
| 仓库下载 | repository.py、CLI | HF/ModelScope/local、revision/checksum/磁盘与 SDK 续传通路；私有地址待配置 |
| 性能/长上下文 | benchmark.py、evaluation.py、tools/validate_gpu.py | 32K–128K/4–64 配置、采集/配对评测工具；无真实主模型报告 |
| KV/留存/ZDR | gateway.py、worker.py | TTL/压力/隔离/reset/多模态清理/日志策略；不是物理擦除或 decode 快照 |
| CLI/API | cli.py、compatibility.py、responses.py | 默认宽容、vLLM 风格 serve、OpenAI 文本/工具调用、429 |
| 视觉/MTP | gateway.py、runtime.py、conversion.py | Base64 入口、视觉清理、MTP 配置与权重转换/评测入口；依赖实际模型支持 |
| 前置安全 | local_safety.py、openjev06.py | 本地可选模型、时限、默认超时放行；准确率局限保留 |
| 测试/运行说明 | tests、tools/audit.py、README、docs | CPU/模拟服务、数值测试、构建与审计证据随包保存 |
| 范围约束 | 全项目 | 不执行 SFT/训练/网页 UI/公测运营 |

代码交付完成不能改写历史测量结果：真实模型-specific 配方仍须依据实际输入填写；CUDA 二进制、四卡效果、128K 质量、MTP 收益和系统级 ZDR 未验收。用户已免除本轮实机要求，这些事项不作为本次编码交付的阻塞。

第三方 vLLM/OpenJev/Decider 原始归档与许可证保留；vLLM 原始源码无修改。详见 audit.md、audit-0.3.0 原始结果、conversion.md；0.2 报告为历史记录。

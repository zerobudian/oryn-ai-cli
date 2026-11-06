# 代码审计：0.3.0 基础与架构专项补充

**当前审查：见 [0.6.0 全代码与自适应审查](review-0.6.0.md)。** 本页保留告警人工处置依据，当前计数与范围以新报告及原始 JSON 为准；此前基线见 [0.3.10](review-0.3.10.md)。

**此前审查：见 [0.3.9 全代码审查与 Blackwell 优化核对](review-0.3.9.md)。** 该轮修复缓存接口注册，保留优化生效条件和性能判断依据。

**此前交付：见 [0.3.8 Blackwell 与分层 KV 审计](review-0.3.8.md)。**

**MTP 新增接入审计：见 [0.3.7 报告](review-0.3.7.md)。**

**全面审计：见 [2026-10-25 全面审计与需求覆盖](review-2026-10-25.md)。** 下文保留早期检查依据与告警处置，不能替代新版本状态。

最新 0.3.2 自审发现并修复两项此前测试未覆盖的兼容性缺口，详见 [本轮报告](review-0.3.2.md)。之前的通过记录不表示没有缺陷，也不证明性能提升。

审计对象：本次编码交付的请求兼容、转换/加载适配、服务生命周期、缓存/留存与决策边界。方法：人工逐文件审查、Ruff F/E9、Bandit、CPU 数值/合成服务回归，以及固定 vLLM 源码接口 AST 对照。原始结果见 audit-0.3.0；不将本报告称为第三方独立审计或 GPU 验收。

## 已发现并修复

| 问题 | 影响 | 修复与回归 |
|---|---|---|
| role/content type 直接做集合成员检查 | 列表/对象字段可触发未处理 500 | 先检查字符串类型；畸形 JSON 回归 |
| 只检查 reset HTTP 状态 | 上游 HTTP 200 success=false 被误当清理完成 | 必须正文 success=true；失败保持准入关闭并可重试 |
| 缓存 epoch 变更未轮换盐 | 未覆盖的状态可能继续使用旧命名空间 | 成功清理后轮换随机 HMAC secret；salt 在锁内生成 |
| 视觉缓存不受 prefix 开关完整控制 | processor/encoder 数据可能跨请求保留 | processor cache=0、覆盖客户端 UUID、ZDR 空闲清理 mm/encoder，清理失败阻止后续准入 |
| 日志 open 跟随符号链接/已有宽权限 | 内容可能写入非预期位置 | O_NOFOLLOW/NONBLOCK、regular file 检查、fchmod 0600 |
| 后端退出只处理 leader | 多进程 GPU worker 可能遗留 | 独立进程组，TERM/限时等待/KILL 清理所有后代 |
| n>1 未纳入容量计数 | 并发上限失真 | 按 n 占用和释放 sequence slots；超限 429 |
| 私有 kernel 类型或格式混淆 | MX 存储可能被误解为普通 FP8 | 独立量化元数据、E8M0/值编码和 roundtrip 测试、显式 runtime groups |
| 转换产物覆盖/部分目录可见 | 破坏旧产物或留下半成品 | staging、Linux renameat2 NOREPLACE、输出/输入哈希、失败清理 |
| 插件类定义在注册函数局部 | spawned worker 无法可靠序列化类 | 改为顶层可导入 vllm_quant.BudianMixedConfig |
| 非关键 SDK 扩展直接 400 | 不必要的客户端不兼容 | 默认规范化，严格模式可选；引擎边界仍保护 |
| Responses 直接透传绕开本地检查的风险 | 协议入口可能拥有不同安全/留存路径 | 统一转入既有 Chat admission 和本地决策路径，流式转码保留清理所有权 |

对上游源码核查还确认：当前固定快照不存在旧 `--calculate-kv-scales` 参数，因此未保留该旧 flag；FP8 KV 依靠实际 checkpoint 缩放和所选后端，不伪造动态校准能力。插件构造器与 prefix reset 成功语义有独立 source-contract 记录。

## 自动扫描结果及人工处置

Ruff F/E9 无发现。Bandit 原始结果保留全部告警，无 HIGH；存在的告警按下表人工审查，未通过全局屏蔽来制造“零告警”。最终精确数量及工具版本以 summary.json / bandit.json 为准。

| 规则 | 涉及位置 | 人工结论 |
|---|---|---|
| B404/B603 | hardware/runtime/worker 的 subprocess | 固定解释器或 nvidia-smi，以 argv 列表执行，没有 shell=True；模型/配置作为单独参数。属于已审查的必要进程调用，不是确认的命令注入 |
| B607 | nvidia-smi PATH 查找 | 继承本地管理员 PATH；不从请求构造可执行文件。需要可信安装环境，未宣称在恶意 PATH 下隔离 |
| B615 MEDIUM | OpenJev AutoTokenizer/AutoModel.from_pretrained | 读取本地目录、local_files_only=True、trust_remote_code=False；模型运行环境另外离线。误报的远程未固定 revision 风险，固定下载来源及哈希见 decision_models |

CPU 测试覆盖真实 MX 数值编码/解码和 FP8 scale、LoRA/DoRA/rsLoRA、转换文件与原子发布；覆盖兼容规范化、工具 ID 关联、额外字段/引擎边界、Responses 文本/工具流、API/缓存/ZDR、进程/socket 生命周期。插件分发测试使用合成上游类型，source-contract 比对真实上游定义；二者均不替代实际 kernel import/forward。

## 保留的边界与限制

- 真实张量语义和 runtime prefix 仍须依据实际模型填写；哈希/形状/全消费检查不能证明人工指定的 LoRA 目标语义正确。
- 内部 vLLM API 必须与锁定源码兼容；跨版本更新须重跑接口检查与实际加载。保留其他平台源码不等于某一个 CUDA wheel 支持全部硬件。
- 兼容模式只修复等价表示和忽略非关键扩展；不猜歧义 tool result，不执行模型本身没有的能力。best_of 被忽略会改变旧客户端的候选重排语义，响应有规范化标记。
- Responses 为无状态子集；不支持 previous_response_id、后台任务、服务器会话或厂商内置工具。原始思考内容/签名不作为跨厂商协议保证；完整对话须由客户端提供。
- standard 预检允许缺少人工验收证据，响应配置明确标为 unverified；verified 保留严格门禁，不把人工 passed 当作独立事实证明。
- ZDR 是应用不持久化请求的策略；不提供 swap/APM/外部代理、显存物理清零或历史日志自动删除保证。在途请求仍需要内存，TTL 按周期排空，不是每会话快照。
- 决策超时默认放行符合用户要求，会使超出能力/预算的请求未经完整分类。公开小模型已知误判和 CPU 时延不因代码审计而消失；没有新的准确率声明。
- 本次未进行私有模型 forward、CUDA 编译、四卡性能、128K/MTP 质量或系统级 ZDR 验收；按用户最新范围，这些不阻塞本轮编码交付。

没有以假权重、模拟服务或 AST 检查伪造主模型性能证据。报告与源码、测试、构建包一并持久化。

## 0.3.1 专项补充

本轮只新增 SM89/SM120 的 kernel 候选优先级、按实际显存的 batch 候选及 decode/MTP CUDA Graph 大小；没有修改上游源码、量化数学、API/ZDR/决策默认行为或其他架构的选择顺序。官方 NVIDIA 文档来源与哈希见 nvidia-architecture-sources.json，设计对应关系见 rtx-architecture-optimization.md。

审查重点：专用分支的硬件 gate、手动 backend/batch-invariant/实时 LoRA 保护、权重加载前的 kernel 生命周期、独立配置副本、可选依赖/shape fallback 和 OOM 不吞错。18 组 v0.3.0 非目标基线覆盖完整策略、调优矩阵和启动 argv。源代码接口审计涵盖 ModelOpt 构造器、MXFP4 选择属性、loader-v2 注册和 CUDA Graph CLI。

原始扫描和 CPU 回归输出保存在 audit-0.3.1；尚无真实 GPU kernel/吞吐测量。SM120 MXFP4 MoE 默认保持 BF16 activation，不能把 W4A16 直接等同于 FP4×FP4 原生 MMA；实际执行取决于候选 kernel。B12x 等可选包缺失时回退原路径。

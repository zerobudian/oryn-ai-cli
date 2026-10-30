# 全代码复审（0.3.10）

基线为 `01a3c651107328ba5255c259c9d2c64a909020d8`，2026-10-30。按用户要求，先在本地提交并推送 main，再完成 [Google Drive 完整历史备份](https://drive.google.com/file/d/1X_gT8gWvnV43Mp2wY9nqM1Ew6G12UkNQ/view)。备份大小经云端读回核对，本地 bundle 完整性验证通过；哈希及恢复方法见 [备份说明](backup-and-restore.md)。

审查覆盖全部 **27 个自有运行模块、14 个 Python 工具、22 个测试文件**，并核查 CI、打包、示例配置、许可证、关键运行文档及依赖。逐文件清单与哈希见 [review-inventory.json](audit-0.3.10/review-inventory.json)。历史发行包及历史报告作为原始记录保留，不当作当前执行代码。

这是内部代码审计，不是独立认证或不存在缺陷的保证。完整上游 vLLM 验证所有原始文件的完整性，并复核本项目使用的量化、缓存、MTP 接口；没有逐行审计上游全部代码。

## 已修复的问题

| 影响 | 基线缺陷 | 修复 |
|---|---|---|
| P1 | 有限 FP32 权重的 MX 反量化结果可能溢出，仍发布产物并写入 Infinity 误差 | 发布前检查 roundtrip 有限性；误差用 FP64 相减；manifest 禁止非有限 JSON；失败不留下输出目录 |
| P1 | FNUZ 等其他低精度浮点源可能被当普通浮点直接转型，丢失量化缩放语义 | 所有 F8/F4 源要求显式、受支持的反量化路径；不支持的格式明确拒绝，不猜测 scale |
| P2 | 超大但有限的 GiB 配置、极大 LoRA alpha/rank 或错误 A/B 类型触发溢出/非预期异常 | GiB 以整数比换算；配方数值与引用先验证，容量不足明确报错 |
| P2 | 重复 serve 在拒绝启动前覆盖运行中的配置；状态写入可能被读到半截；记录失败可能遗留 supervisor | 先取得服务所有权再保存；状态原子替换；记录失败终止并回收新进程 |
| P2 | 模型/索引/tokenizer JSON 错误类型、重复键、未知 dtype、空 adapter 边界检查不足；非整除 head 几何产生错误 KV 估算 | 加强元数据/字节范围检查，保留已知 FNUZ/E8M0/F4 头部识别；空 adapter 仍拒绝当合并模型；无法建立几何时不估算 |
| P2 | 带时间戳的 KV gauge 可能漏判压力；缓存维护失败但 health 仍报告 ready | 正确读取 gauge 数值；清理待完成/资源保护关闭时 readiness 返回 503 |
| P2 | Benchmark 可把只有 DONE 而无 finish_reason 的流计为成功；评测可接受带 error 的响应；坏 JSON 可能中止整批评测；NaN 显存可能记为零 | 严格区分有效完成与失败请求；检查输出预算；畸形响应记为失败；无效显存样本不记作测量 |
| P2 | Responses strict 模式在兼容转换后才查字段；非法 Unicode 被归为服务故障 | 在桥接前检查原始字段；三个接口统一拒绝无法编码的 Unicode，返回 400 |
| P3 | 部分运行说明仍指向早期版本及 Ada 默认策略 | 补齐当前文档索引、全部配置参考、恢复说明与本轮报告，保留历史原文 |

P1/P2 是本次工程审查的影响分级，不是 CVE。修复没有删除其他显卡源码，没有新增 CUDA kernel，也没有更改已选定的 MTP 默认行为。

## 验证结果与证据

- **163 项 CPU 测试通过，零失败、零跳过**：[统计](audit-0.3.10/tests-summary.json)。真实文件、CPU 张量计算和进程/socket 测试覆盖转换失败不发布、重复前台启动、磁盘错误清理、缓存和 ZDR；主推理后端为合成服务。
- **1,200 组确定性请求组合**通过实际 ASGI 网关：665 次 400、535 次 200，无 5xx、未处理异常或容量泄漏；ZDR 目录为空。[记录](audit-0.3.10/request-boundaries.json)，可通过 `tools/validate_boundaries.py` 重跑。这是有限组合测试，不是穷尽所有输入。
- 字节码、Ruff F/E9、固定上游 **11 项接口契约**、原生 AV **3 组 CPU 数学检查**及缓存处理函数 **3 组 CPU 集成检查**通过：[汇总](audit-0.3.10/summary.json)。
- Bandit 无 HIGH；原始 LOW/MEDIUM 记录与人工处置保留，见 [扫描结果](audit-0.3.10/bandit.json) 和 [处置依据](audit.md)。未全局屏蔽告警。
- 已安装运行/转换依赖的公开版本查询无已知漏洞；私有项目包、CPU Torch 本地版本有数据库跳过记录。另查 Torch 对应公开版本无已知漏洞。见 [依赖记录](audit-0.3.10/dependencies.json) 和 [Torch 查询](audit-0.3.10/torch-public-version-audit.json)。未安装的全部可选安全模型/CUDA 依赖不在这份安装环境扫描范围内。
- 三份第三方源码归档哈希通过，vLLM **8,410 个原始常规文件未修改或缺失**：[完整性记录](audit-0.3.10/vllm-integrity.json)。
- Linux Python wheel/sdist 构建并安装验证，见 [安装包检查](audit-0.3.10/package-smoke.json)。这是 Python 包，不是 vLLM CUDA 二进制。

修复前的失败证据保留在 [regression-before.json](audit-0.3.10/regression-before.json)、[原始输出](audit-0.3.10/regression-before.txt) 与 [重复启动复现](audit-0.3.10/duplicate-serve-before.txt)。不覆盖失败记录来制造全程通过。

## 当前交付边界

发行目标仍为 **FP8／FP4 权重 × BF16／FP8 KV**；完整 BF16 模型不是发行目标，敏感张量、激活、LoRA 合并和 KV 所需 BF16 路径保留。最终 FP4 packing 和缩放依真实 QAT 产物确定。

Blackwell 是主力维护目标；Ada auto 使用 portable，其他架构完整源码和原有路径保留。专项分发只对合适的 budian_mx 层生效，候选调度和 CPU KV 不保证提高速度。性能判断与生效条件继续见 [0.3.9 报告](review-0.3.9.md)。

真实模型尚未提供。最终逐模块精度表、合并语义、GPU kernel 加载与执行、FP4/FP8 四轮质量、128K、视觉、MTP 收益、混合状态 CPU KV 搬运和长期稳定性均未实测。推荐器仍限单卡普通全注意力估算；CPU KV 是固定池与全局代次，非逐会话快照。监测不是硬显存配额。可选决策模型仍有既有准确率/时延局限，未完成默认放行。

本轮可以交付并合并的是代码修复、回归证据、构建包和文档；不据此宣布模型/GPU 已达到生产验收。

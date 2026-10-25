# 0.3.7 自适应 MTP 接入审计

范围为本轮配置/CLI、统一 MTP 计划、服务子进程与离线 harness 接线、证据绑定和文档。接入的是固定 vLLM 原生 AV，不是新实现的 MTP、DSpark drafter 或 CUDA kernel；其他架构调度/kernel 文件未修改。

## 本轮结果

- 123 项 CPU 测试通过，零跳过，包括 18 组非目标架构历史计划/argv 基线、已有 ZDR/429/安全超时默认放行回归。
- 新增 8 项配置/边界测试与 1 项实际 CPU 子进程接线测试；子进程运行的是模拟后端，不能说明 MTP 被执行。
- 固定上游 10 项源码契约检查通过，新增项同时核对 AV 标志和通用在线估计器，避免只识别旧 DSpark 专用字段。
- 3 组上游数学函数以 CPU/合成输入执行通过：置信度/零预算分配、图 padding 成本表、成本相关预算选择。没有执行 Triton 在线拟合或 GPU graph。
- Ruff F/E9、字节码与 Bandit 检查通过；Bandit 原始告警保留，无 HIGH。此前 subprocess/PATH/本地 from_pretrained 的处置见 [总审计说明](audit.md)。

原始证据见 [audit-0.3.7](audit-0.3.7/summary.json)、[测试统计](audit-0.3.7/tests-summary.json)和[CPU 数学检查](audit-0.3.7/adaptive-cpu.json)。GitHub CI 对提交重新执行同一套门禁。

wheel/sdist 构建完成，19 项仓库外安装检查通过，含原许可证字节核对、CLI 新默认和手动关闭；见 [安装检查](audit-0.3.7/package-smoke.json)和[安装包及 SHA256](../delivery/0.3.7/README.md)。固定 vLLM 8410 个原始文件校验未变，见 [完整性记录](audit-0.3.7/vllm-integrity.json)。

## 人工审查

| 边界 | 结论 |
|---|---|
| 新默认与兼容 | MTP 关闭时没有 AV argv/env/graph 变更；开启 MTP 才默认 AV；手动关闭后恢复旧 spec config，不向旧 vLLM 传未知 AV 标志 |
| 配置安全 | 布尔字段严格校验；profile 为正整数且不超过模型长度；eager 冲突和明确禁用 V2 提示报错；不修改父进程环境 |
| 源码安装 | 兼容 wheel 与 PEP 660 editable 安装，定位顶层包 spec 不执行 vLLM/CUDA 导入，回归覆盖元数据与源码分离 |
| 真实支持 | 静态检查只表明源码存在对应接线；actual backend/模型/dtype/shape/容量仍由上游加载验证，不冒充 GPU 能力探测 |
| 固定与自适应 | 不修改验证器/接受阈值，不使用 synthetic 或有损验证。没有自行添加不受验证的 token |
| LoRA/MX | 已合并检查点继续按实际映射加载；不能把普通 MTP 头当 DSpark 置信度头；上游在线估计器是否适合真实微调与量化结果需验证 |
| ZDR 与状态 | 新增状态仅有 MTP 配置、两个白名单环境参数，不包含请求或密钥；未新增用户内容持久化、在线系数保存或分类 API |
| 验收凭证 | preflight 环境包含草稿上限/AV/编译/成本上下文；verified 模式另需 AV kernel、质量、性能证据，不能重用旧固定长度结论 |
| 错误处理 | 不以后台重试、OOM 吞错或静默禁用 AV 来制造成功。失败需修正实际兼容配置或显式关闭 AV |

## 已知未验证与剩余能力

没有 GPU、真实主模型、训练后的 MTP、MX 混合精度组合、128K 或实测性能结果。原有自动资源联合推荐/逐会话严格 TTL 的部分实现边界没有因本轮接入而消失。本轮也未新增接受率监控面板；实际接受率和成本模型继续由上游计算。

完整使用方法、旧配置迁移和上游来源见 [MTP 自适应验证](mtp-adaptive-verification.md)。默认 K 上限仍为 1，不宣称这能带来更长草稿的性能收益；手动增大前应核对模型支持。

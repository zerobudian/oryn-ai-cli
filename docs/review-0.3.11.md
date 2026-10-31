# NVFP4 优先推荐与加载接入审查（0.3.11）

基线为 main `725c11cee2b9a70bf8955b361ddd67531eda4e30`。本轮范围仅为按用户要求预留 NVFP4 原生加载兼容，**不开展 NVFP4 模型/格式验测，不扩大四组验收矩阵**。

后续指示已纳入：Blackwell 推荐顺序为 NVFP4 优先、标准 FP4／MXFP4 回退。recommend 仅增加推荐信息，不改变当前检查点、容量估算或自动下载行为；没有运行故障后切换到不同模型，也没有把 NVFP4 格式转成 MXFP4。此推荐不是实测优势声明。

实现和人工审查涉及 model 的实际元数据识别、runtime 的 sidecar loader 参数、worker 的未验证状态、convert 的格式隔离和 GPU 验测入口的范围排除。复用固定 vLLM 的 ModelOpt NVFP4/W4A16、含 NVFP4 的原生混合配置及 compressed-tensors 路径；没有新增量化器、内核或模型排除规则，没有修改上游源码。

重点检查：嵌入元数据优先；已有逐层映射不被 stale sidecar 覆盖；旧 ModelOpt mixed 元数据可从 sidecar 取得逐层映射；sidecar-only 依 producer/算法补充 loader，不依据目录名猜测；混合检查点不强制按纯 NVFP4 加载；NVFP4 不进入 budian_mx 的 E8M0/32 配方；验测工具在 GPU 探测和 vLLM 导入前返回 outside_validation_scope。standard 模式明确未验证，verified 模式不能用人工 passed 掩盖范围外状态。

软件回归：**原有 163 项 CPU 测试通过，零跳过**，没有新增 NVFP4 测试；原有 1,200 组请求组合、11 项上游接口契约、AV 三组 CPU 数学及缓存三组 CPU 集成检查通过。Ruff/字节码通过，Bandit 0 HIGH、12 LOW、3 MEDIUM 原始告警保留。证据在 [audit-0.3.11](audit-0.3.11/summary.json)。这些检查不覆盖 NVFP4 数据分支的运行正确性，不称为 NVFP4 验收通过。

Linux Python wheel/sdist 与安装包检查独立交付于 delivery/0.3.11；不包含 CUDA 编译产物或真实模型。已有其他架构快照回归继续通过，Blackwell/MX 执行策略、MTP 默认、KV 参数、主模型空地址及全部旧测试文件均保持原样。

使用与范围说明见 [NVFP4 预留兼容](nvfp4-compatibility.md)。本轮没有 NVFP4 真实权重、GPU 试载、数值误差、质量、视觉、128K、MTP 收益或吞吐结论。若以后需要这些结论，应由用户另行扩展验收范围。

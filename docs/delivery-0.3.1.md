# 0.3.1 Ada / RTX Blackwell 专项交付

范围：用户指定两个架构，包含 4080/4090 及双倍显存版、5090、RTX Pro 5000/6000 Blackwell；其他显卡的兼容性与既有优化保留。

本轮已查阅 NVIDIA Ada/Blackwell tuning、CUDA GPU capabilities、CUTLASS SM120 GEMM 和兼容性文档。来源、抓取时间与内容哈希保存在 nvidia-architecture-sources.json；架构事实和实现对应见 rtx-architecture-optimization.md。

实现：SM89 优先已通过配置检查的 Marlin 打包权重路径；SM120 增加 b12x/CUTLASS 优先候选。选择接入实际 MX 权重加载生命周期，不是仅增加配置名称。默认 MoE 保持 BF16 activation，不将 MXFP4 存储自动解释为 FP4×FP4 计算。依赖/shape 不支持时保留原选择器，手动 backend 与确定性要求优先，OOM 等实际错误传播。

实际检测的显存决定批次起点，驱动预留容量不会把 48GB 卡误判为 32GB 档；长上下文高并发限制 activation budget。decode/MTP CUDA Graph 形状按实际请求上限构建，eager 和显式参数可覆盖；关闭新开关可恢复旧版 Ada/SM120 路径。

验证：82 项 CPU 数值/模拟服务/选择器回归通过；18 组 v0.3.0 非目标基线逐项比较完整策略、调优矩阵和启动 argv，保持一致。Ruff F/E9 无发现，Bandit 无 HIGH；10 条既有 LOW/MEDIUM 告警继续保留原始输出与人工处置。源代码接口检查通过，完整 vLLM 8,410 个原始文件无修改。API、缓存、决策、转换数学和其他平台原有功能保留。

交付包括 Python wheel/sdist、完整项目源码与 Git 历史、审计/测试报告、官方文档来源清单、恢复与校验文件。完整交付包继续附原始 vLLM/OpenJev/Decider 归档；不包含 GPU 工具链或模型权重。

本次按既定范围完成编码与审计；没有 GPU forward、CUDA 原生编译和性能实测，不提供虚构加速比例。上述 CPU/合成 backend 检查不能代替实际硬件对 kernel 运行、显存和质量的验收。

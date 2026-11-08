# 0.6.2 剩余限制闭环清单

基线 main `9e6af4bc89977666ccb6ef08a0db5fbcb6d38002`。上一轮确认缺陷已关闭；本轮不能把没有硬件/权重的项目改成通过，也不以新增名称冒充旧功能重新交付。

| ID | 当前证据/状态 | 本轮动作与验证 |
|---|---|---|
| R01 | OpenAI 3.46.0 高层 get_final_response 只识别 completed，incomplete 会 RuntimeError | 实现使用公开事件协议的同步/异步收尾收集器，正确区分 completed/incomplete/failed；不修改 SDK 全局行为或伪造 completed；真实 SDK + HTTP 回归 |
| R02 | validate_gpu 与 worker 启动设置不一致：缺 ORYN_AV_CPU_COST_OPTIMIZATION | 复用现有 av_cpu 环境策略，核对生产/烟测默认开关、架构/手动覆盖；不启用实验 D2H |
| R03 | 四组 NVIDIA 烟测需逐个手工启动，容易混用配置/报告 | 增加固定四组的串行子进程协调入口与空模板；超时/首个失败停止，独立 CUDA 进程，不改用户配置或猜权重；CPU 验证调度合同，当前缺 GPU 时明确 blocked |
| R04 | 已有 Drive 校验仅到云端元数据 | 经连接器取回真实云端 ZIP/bundle 后下载文件引用，重算 SHA；只有实际匹配才更新云端字节验证状态，签名地址不进入报告/仓库 |
| R05 | Oryn 权重、NVIDIA/Metal/nvcc、128K 质量、MTP 收益与真实吞吐无执行条件 | 保留硬件待验收与每阶段可执行入口；GPU 烟测不冒充质量/性能验收；NVFP4 继续排除在正式四组之外 |
| R06 | 收尾器最终复审：参数校验失败时调用方已打开的流也应关闭 | 参数验证纳入 finalizer；非法消费/关闭期限采用安全关闭预算，已有错误不被清理错误覆盖；同步/异步非法参数关闭计数回归 |

顺序：计划/本地检查点与修改前完整历史备份 → 实现及疑点回归 → 全部适用 CPU/上游接口、真实 tiny 文本/视觉、安装/恢复 → PR CI → main exact-commit CI → 完整源码/历史/SHA/Drive 回执。保留 Apache-2.0 与原始上游源码/许可证、其他 GPU 路径、空模型来源与 ZDR。

## 本轮处置

R01：已提供并测试项目兼容收尾方法，真实 SDK 同步/异步 incomplete 不再经该方法误抛“缺 completed”；原 SDK 方法未改变，必须按 [说明](response-client-and-matrix.md) 使用替代收尾，不假报所有第三方调用都已修改。

R02：已修复、回归。R03：入口和 CPU/真实子进程合同完成，空模板 execute 以 blocked/退出码 2 结束，没有运行模型。R04：0.6.1 原始云端 ZIP/bundle 已独立下载、SHA 匹配并完成完整恢复；新版本结果另以最终回执为准。R05：保留 blocked，缺实际权重/硬件不能宣称通过，不尝试替换模型或虚构结果。

R06：已修复并回归；非法 allow_incomplete、消费期限及关闭期限也会关闭已打开的流；主错误仍保留。

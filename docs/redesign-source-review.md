# 改版中的上游接口核查

范围：固定 vLLM `ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77`（历史：ecd1e125 时期）与本轮实际使用的接口；当前锁定已升级为 `1c6a23c270ec8278efe23a0bdec04487c4718e5a`，下表结论需按新快照复核。这里不是“已审完所有上游代码”的结论；完整原始归档保持不变。

| 路径/接口 | 核查结果 | 本轮处置 |
|---|---|---|
| offloading_connector.reset_cache | 无会话参数，调用 scheduler 的全局 reset | 不能据此声称逐会话驱逐；当前只在安全空闲调用全局 reset |
| kv_offload/factory.OffloadingSpecFactory | 支持 CPU、tiering 及 out-of-tree spec，默认 CPU | Oryn 配置显式绑定 CPUOffloadingSpec，未启用磁盘层或未知自定义 spec |
| kv_offload/cpu/spec.create_worker | CUDA 默认 SharedOffloadRegion，路径位于 /dev/shm | ZDR CPU 池先核实 RAM-backed 文件系统，再计算 RAM/cgroup/shm 预算；路径名字本身不构成 RAM 保证 |
| cpu/manager 的缓存策略 | ref_cnt 保护活动传输，驱逐和元数据相互协调 | 未绕过 manager 修改 allocator 指针；保留原生 LRU 与 reset_running_requests=false |
| auto_awq/auto_gptq | 已整合到 mixed-precision linear 分发 | 不使用过时 awq_marlin/gptq_marlin 模块名硬编码加载，也不在权重重排后切换不匹配 kernel |
| mixed_precision/marlin.can_implement | 需要检查平台、权重量化类型、group_size 和 TP 分区 | 仅凭 Ada 型号或 bits=4 不承诺 kernel 可运行；实际检查留给固定上游分发器 |
| auto_awq._convert_awq_to_standard_format | 全层解包/重排，可能同时持有较大的暂存张量 | 新增可逆、显式启用且仅 SM89 的实验分块补丁；固定源码 CPU 位级对照通过，实际 GPU 数值和显存收益未验，默认关闭 |
| auto_awq.AutoAWQMoEMethod | 上游形状检查接受 `group_size=-1`，但创建权重时直接整除 `-1` 导致负维度；同版本 GPTQ MoE 将其作为单组 CHANNEL 处理 | 原始方法 CPU 复现，新增默认不应用的哈希绑定候选；完整权重加载、GPU 数值和质量未验证，与分块 AWQ 补丁不可叠加 |
| 自有 MX converter | packed .qweight 可能绕过旧 .weight 整数保护 | 已在配方和执行入口拒绝 AWQ/GPTQ 与未标明格式的 packed 整数源，CPU 回归保护 |
| speculative.py 与 V2 speculator | `enable_adaptive_verification` 的字段说明仍写仅 DSpark；同一版本验证逻辑存在非 DSpark 分支，V2 speculator 中通用 `OnlineAcceptanceEstimator` 由该开关启用 | 上游文档和代码的支持范围表述不一致；源码合同仅证明路径存在，不能证明任意 Qwen/MTP、attention backend 或量化组合运行正确，列入真实模型/GPU 前向验收 |
| scheduler.schedule | `long_prefill_token_threshold` 仅在运行与等待请求合计大于一时生效；可选 adaptive 门限按 token budget 公平份额设下界；KV 不足时按策略选择可安全释放的请求抢占 | 沿用上游调度，不把网关动态限额称为运行期修改引擎调度。预填公平性和抢占成本仍需目标负载实测 |
| scheduler.reset_prefix_cache | `reset_running_requests=true` 会抢占运行请求并丢弃过期输出；默认仅在可重置时清理，外部 connector reset 是独立操作 | 桥接层禁止重置运行请求；失败保持保护，不能宣称单会话到期删除或所有硬件状态均已擦除 |
| V2 adaptive_verification | 实际初始化检查 attention backend 是否支持变长 CUDA graph，失败时明确建议关闭 AV；源码类/flag 存在不证明该检查通过 | 自动 MTP 结构探测后的 AV 仍可能在真实 backend 初始化时报错；记录为阻塞性实机兼容风险，不能把结构探测当成可运行性证明或吞掉 CUDA 错误热切换 |
| v1/metrics/loggers.py 与 stats.py | `vllm:prompt_tokens` 递增的是 `iteration_stats.num_prompt_tokens`，该属性返回 `prompt_token_stats.total`，包含缓存命中；与日志显示的 computed prefill 不同 | 只计算上游计数采样窗口的逻辑 token 速率，注明含缓存及记账时机；不称作实际 GPU 计算吞吐或瞬时峰值，多个引擎序列保持未知 |

下一阶段仍需对真正执行的调度、MTP/AV、KV 各状态类型、多模态处理和内核接口完成逐项审查。没有目标权重/GPU时，应区分静态接口证据、真实 CPU 运算、模拟进程/缓存与实际 CUDA forward，不能互相替代。

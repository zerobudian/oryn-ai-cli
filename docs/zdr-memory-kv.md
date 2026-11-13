# ZDR 与内存 KV

本改版把请求日志与 KV 缓存分开配置。`retention=zdr` 不写请求内容，允许 GPU 内存前缀缓存和显式配置的 CPU 内存卸载池；`retention=data_retention` 才记录请求内容。两种模式都允许独立的无内容性能统计日志，使用同一个 state_dir。旧 kv 和 logs_and_kv 名称作为兼容别名保留。ZDR/旧 kv 及 Ultra 都禁止启用安全器。

`kv_retention_enabled=true` 是 vLLM 路径默认值；`--no-kv-retention` 关闭前缀保留，不因此开启日志。Apple 后端尚不支持跨请求 KV，继续走其原有请求内状态清理。CPU 池默认关闭，可以显式配置 cpu_kv_cache_gib；该池固定使用 CPUOffloadingSpec，不启用磁盘层或自定义远端 connector。ZDR CPU 池要求检测到 /dev/shm 是 tmpfs/ramfs，容量仍受真实 RAM、cgroup、shm 和预留约束，无法确认时直接报错，不把磁盘当内存。

复用仅在相同显式 X-Budian-Session 下发生。服务端用当前启动私钥派生隔离盐，不记录会话标识或用户文本；未提供会话标识的请求使用独立命名空间。客户端需继续提供完整历史，KV 不是服务器保存的明文对话数据库。ZDR 图片使用请求独立 UUID，空闲后清理 processor/encoder 状态，不因为文本 KV 打开就保留跨请求图片特征。

当前回收仍是原生 LRU 加安全空闲时全局 reset：GPU-only 默认 600 秒，CPU 模式保留旧代次语义。现有接口不能直接表达逐会话 GPU 10 分钟后再 CPU 30 分钟、命中重置且选择性物理回收；该项尚未实现，不能把全局代次替换命名后当作完成。在途块不强删，清理失败不能提前推进代次或轮换盐。

固定上游 `vllm/v1/kv_offload/base.py` 的 `lookup`、`touch` 和 `prepare_load/store` 以 `OffloadKey` 块及请求级 `ReqContext.req_id` 工作；`prepare_load` 会保护块直到 `complete_load`。`cpu/manager.py` 在空间不足时只通过策略驱逐无引用块。它们没有直接接受网关 `x-budian-session` 并提供按会话失效的公开接口，也没有保证 GPU 10 分钟后才搬至 CPU。要实现所需语义，需要跨网关、scheduler 和 connector 建立经过审计的会话与块归属、命中时钟和引用保护，并在目标 GPU 上验证复制、活动请求及混合状态；单纯记录网关请求时间或轮换 salt 只能改变可见性，不能证明物理驱逐。

本轮有 CPU/ASGI 隔离、日志、配置和参数检查；没有真实 GPU→RAM→GPU 搬运或目标模型缓存命中性能数据。应用不写请求内容不等于操作系统物理擦除保证，部署时仍须管理 OS swap、转储、代理和既有日志。

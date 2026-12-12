# 固定 vLLM 的逐会话 KV 接线缺口

以下针对仓库锁定的 vLLM `e6cb0014d5d6295c3cd09dc73208b024e8937d7e` 源码，属于接口分析，不是 GPU 实测结论。`observe` 的完成回调仅采集有限的别名快照；它不能证明某块独属于该会话，也不能证明该块有完整的 RAM 副本。`enforce` 继续拒绝启动。

**2026-12-12 软件复核。** 下列观察面已经实现并有 CPU 合同测试，但全部默认关闭，且都**不**提供独占证明或回收授权：

| 机制 | 代码/证据 | 当前边界 |
| --- | --- | --- |
| 所有权生命周期事件 | `upstream/patches/session-kv-ownership-events.patch`、`budian/session_kv_ownership.py`、`budian/session_kv_connector.py`；`tests/test_session_kv_ownership.py`、`tests/test_session_kv_ownership_patch.py` | 补丁默认不应用；已覆盖 anonymous `started`、prefix/computed 命中、请求结束释放和 prefix reset；块复用仍依赖单独的池事件补丁，索引默认 incomplete |
| GPU 池复用/别名/reset 事件 | `upstream/patches/session-kv-pool-events.patch`、connector 的 `_oryn_pool_event`；`tests/test_session_kv_pool_patch.py` | 补丁默认不应用；只读回调，不改变原生调度 |
| 空闲唤醒 | `upstream/patches/session-kv-idle-wakeup.patch`、`SessionKVObservingConnector.oryn_idle_timeout/oryn_on_idle_timeout`；`tests/test_session_kv_idle_integration.py` | 仅 observe；真实多 engine、shutdown 与定时器生命周期未验证 |
| GPU→CPU 副本观察 | `budian/session_kv_copy_observation.py`、`SessionAwareManager.observe_finished_cpu_copies`；`tests/test_session_kv_copy_observation.py` | 锁内只读快照；按请求/key/块排除可归因的在飞工作，并支持有界 late-observation；仍不保留授权 |

因此，本文件的结论不是“逐会话回收已完成”，而是“观察/记账接线的软件部分已存在，权威事件覆盖与真实迁移仍缺”。

1. **完整所有权。** `vllm/v1/core/kv_cache_manager.py` 的 `get_computed_blocks`（315 行）与 `allocate_slots`（428 行）涉及 prefix 命中和块分配；`vllm/v1/core/sched/scheduler.py` 的 `_preempt_request`（1973 行）直接释放块，而不会经过 connector 的完成回调。需要一个调度线程上的完整观察接口，为每次 prefix 命中、分配、抢占、完成、复用和 reset 关联会话或匿名请求、pool、块 ID、完整别名与 generation。匿名请求也必须计入共享者；采集上限、未知布局、缺失回调或进程重启都应使对应块的独占状态变为未知。**软件现状：** 可选 `session-kv-ownership-events` 已补充 anonymous `started`、prefix/computed 命中、请求结束释放与 prefix reset 事件；块复用仍依赖 `session-kv-pool-events`，任一缺口都会使索引保持 incomplete，且未做 GPU 或多进程验收。
2. **CPU 副本。** `vllm/v1/kv_offload/base.py` 的 `OffloadKey` 是 `hash + group_id`，GPU 的 `BlockHashWithGroupId` 使用相同编码；但 `vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py` 允许一个 CPU chunk 覆盖多个 GPU 块，不能始终按单块别名直接查 CPU。需要由 native scheduler 提供块到完整 chunk 的对应关系，并在 manager 锁内确认所有必需 chunk 已成功写入、可读且在 GPU 失效之前受保留策略保护。部分块、缺失组和 recurrent/Mamba 状态不可作为完整副本。**软件现状：** `observe_complete_copies` 已实现锁内只读的 GPU 块→CPU chunk 观察，逐块核对完整 chunk、边界哈希、ready 与引用状态；late-observation 只在有界窗口内复查 CPU 状态，不重新证明 GPU 块关联，也不保留授权。
3. **在飞传输。** `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` 的 `_track_store_job`（1690 行）和 `_block_id_to_pending_jobs` 并非所有 GPU 传输的完整索引：普通非滑窗写入的部分 fence 在 `request_finished`（2084 行）后才加入，load 走另一条路径。需要覆盖所有 worker、load/store、异步完成及 deferred fence 的块级快照，在调度安全点和 manager 锁内确认无在飞工作。`BlockPool.unpin_blocks` 的复用 watcher 只有每块一个槽位且会改变引用，不能作为通用观察接口直接覆盖。**软件现状：** 当前 observe 已按 `_job_statuses` 的请求 ID、key、fenced/deferred block 与块级索引逐块归因，未归因或 reset fence 存在时保持保守不报告；这只改善只读观察，仍不足以证明所有 worker 的完整在飞状态，不能作为回收授权。
4. **空闲唤醒。** `vllm/v1/engine/core.py` 的 `_process_input_queue`（1903 行）在空闲时阻塞等待输入；scheduler 的 `has_requests`（3680 行）可由 connector 的 `has_pending_push_work` 保持引擎运行。需要让引擎按最早到期时间可中断地定时唤醒，再由调度线程执行一次有界 sweep；不能靠后台线程直接修改 BlockPool，也不能令 `has_pending_push_work` 持续为真而忙轮询。新请求、reset、shutdown 与多 engine 的定时器生命周期都要覆盖。**软件现状：** idle-wakeup 补丁与 connector 的两个回调已实现，引擎方法、锁、重复到期、新请求、reset 和关闭有 CPU 合同测试；补丁默认不应用，真实引擎和多进程行为未验证。
5. **安全执行与验收。** 连接以上接口后，GPU 回收需在同一安全点重新核对 generation、会话活动、完整别名、独占性、引用数、CPU 副本和全部传输，再调用 `budian/session_kv_gpu.py`；CPU 回收需持锁核对独占、ready、引用和租约，再调用 `budian/session_kv_cpu.py`。还需真实 NVIDIA GPU 测试 D2H/H2D、共享前缀、Mamba 状态、复用和压力时序。当前原语删除前缀索引并归还池内可用块，不意味着 CUDA 预分配池向系统释放显存。**软件现状：** `budian/session_kv_gpu.py`、`budian/session_kv_cpu.py` 尚未绑定到生产调度链路；`enforce` 在 factory 缺 evictor 时以及 preflight 中都拒绝启动，不能把 observe 的计数当作回收已安全。

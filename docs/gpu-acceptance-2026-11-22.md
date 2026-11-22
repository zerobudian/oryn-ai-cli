# GPU 验收报告 — 2026-11-22

> 本报告只记录实际执行过的内容。观察模式（observe）不会执行逐会话销毁；GPU 搬运由原生 offload connector 完成，不代表 enforce 验收。

## 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 SUPER，32760 MiB，sm_89（Ada） |
| 驱动 | 595.71.05 |
| 系统 | Ubuntu 22.04.5，内核 5.15.0-25，128 vCPU，约 503GB RAM，/dev/shm 31GB |
| 引擎 | vLLM 0.32.0，torch 2.13.0+cu130，CUDA 13.0 |
| 模型 | `cyankiwi/Qwen3.8-27B-AWQ-INT4`（ModelScope） |
| 架构 | `Qwen3_5ForConditionalGeneration`，64 层混合注意力（每 4 层 1 个 full attention），MTP 1 层，含视觉编码器 |
| 量化 | compressed-tensors INT4，group_size 32（Marlin kernel） |
| 模型校验 | config.json `8a4c7cc94e338329a92ec9a1bb78cbd86f936de1c26aa82af90361ed5d3ef6a7`；index `82b1bf79f5b61333e83da17ec3bf89c9f178e29395a14c6b3ce3bbc474e1ead8` |

## 被测架构

- `oryn serve`：gateway + supervisor + worker，不是裸 `vllm serve`。
- `session_kv_mode=observe`：vLLM 日志确认加载了 out-of-tree spec：
  `Loading out-of-tree offloading spec 'SessionKVOffloadingSpec' from 'budian.session_kv_spec'`。
- MTP：自动计划选中 `method=mtp, num_speculative_tokens=1`，固定深度（自适应验证关闭）。
- 视觉：`vision_enabled=true`，图片经过网关校验后进入 vLLM 视觉编码器。
- CPU KV：8GiB，`ram_backed_shm`，原生 `OffloadingConnector` + LRU。

## 结果

### 启动

- `host-kv-plan` 正确生成自定义 spec、observe 模式、60/120 秒周期、8GiB 池。
- `oryn status` 最终为 `phase=ready`，显存占用约 25.8GB。
- MTP 计划：`mode=fixed`，`selection.reason=declared_native_mtp_and_weight_groups`，layers=1。

### 文本与视觉

| 场景 | 结果 |
|---|---|
| 冷启动（session-a，5593 prompt tokens） | 200，8.903s |
| 热命中 1（同 session） | 200，6.731s |
| 热命中 2（同 session） | 200，6.733s |
| 冷启动对照（session-b） | 200，8.851s |
| 贪心输出一致性 | **完全一致**（4 个请求 sha 相同） |
| 视觉请求（1×1 PNG） | 200，1.924s，回答 `Pink`，129 prompt tokens |
| 首轮同场景热/冷加速 | 2.62×（另一轮 1.32×，存在波动） |

> 模型是 reasoning 模型；`max_tokens=256` 全部用于 reasoning，`finish_reason=length`，因此文本 `content` 为空，这是预算截断，不是链路失败。

### KV offload

| 指标 | 值 |
|---|---|
| GPU→CPU 累计 | 2.18GB（32 次 store） |
| 12 个不同约 5K-token 会话后的 GPU→CPU | **6.71GB** |
| 重放首个会话 | 200，0.86s |
| CPU→GPU 回载 | **322MB** |
| lookup 同步延迟采样 | 10 次，总计约 0.62ms |

结论：**D2H 与 H2D 都已在真实 GPU 上发生**，数值上未出现输出差异。observe 模式没有干扰原生搬运。

### 代码测试（GPU 主机）

- 104 项 session KV 测试：OK
- 37 项 gateway 测试：OK

## 发现的问题

> 1、2 已在 PR #33 修复；3 的工具链检查与 4 已在 PR #34 修复（preflight 现在会报告 ninja 缺失，page cache 计入可回收内存）。3 的另一半（venv/bin 不在 PATH）仍属部署环境要求。

1. **MTP 自适应验证与 Qwen3.5 GDN 不兼容**（阻塞启动）
   `ValueError: Adaptive verification trims verification requests on device, which the GDNAttentionBackend attention backend does not support.`
   自动 MTP 计划默认开启 `enable_adaptive_verification=true`，导致 backend 退出。临时规避：`mtp_adaptive_verification=false`。建议自动计划识别 GDN/hybrid attention 并关闭自适应。

2. **supervisor 丢弃 backend stderr**（可观测性缺陷）
   `runtime.py`/`worker.py` 将 backend 的 stdout/stderr 设为 `DEVNULL`，失败只剩 `backend_exited / exit 1`。建议保留有界、无内容（或脱敏）的尾部错误，或至少记录异常类型。

3. **FlashInfer JIT 需要 `ninja` 在 PATH 上**
   venv 里装了 ninja，但子进程 PATH 不含 venv/bin，导致 `FileNotFoundError: 'ninja'`。规避：把 venv/bin 放到 PATH 前部，或设置 `VLLM_USE_FLASHINFER_SAMPLER=0`。

4. **CPU KV 预算把 page cache 当已用内存**
   cgroup `memory.current` 约 42GB（主要是 page cache），导致 16GiB 池被拒绝；8GiB 可用。建议预算计算考虑可回收页缓存或提供显式余量。

## 未覆盖

- 264K 上下文、32 并发：32GB 显存与 8K 首轮不覆盖。
- Blackwell FP4 / NVFP4：需要 5090 或 RTX PRO 6000。
- `enforce` 模式：缺少 GPU block 归属桥接与 CPU 逐 key 回收，工厂会拒绝构建。
- 模型质量、长时间稳定性（仅单轮 smoke）。

## 原始证据

`docs/audit-gpu-2026-11-22/`：`gpu.txt`、`versions.txt`、`gpu_test_result.json`、`h2d_result.json`、`metrics.txt`。

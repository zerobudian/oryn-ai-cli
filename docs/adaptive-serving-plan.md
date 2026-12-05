# 自适应服务与上游优化计划（0.6.0）

> **当前目标模型：Qwen4-35B-A3B（2026-12-05）**。事实：`model_type=qwen4_moe`（text 侧 `qwen4_moe_text`），40 层 hybrid —— **30×Gated DeltaNet 线性注意力 + 10×Qwen Sparse Attention（QSA，每 4 层 1 个 full attention）**；256 experts / top-8 + 1 shared；原生 **1,048,576** 上下文；**1 层 MTP**（`mtp_num_hidden_layers=1`，官方推荐 `method=mtp` + `num_speculative_tokens=3` + `index_share_for_mtp_iteration=true`）。权重：BF16 共 105.84 GiB（GPU 常驻 72.7 GB + host n-gram 表 41 GB）/ 官方 FP8 共 60.2 GB（GPU 39.7 GB + host 20.5 GB）。数字与来源见 [Qwen4 模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[四卡硬件矩阵](qwen4-hardware-matrix.md)。**本文中旧模型（27B/FP8 时期）的数字与结论只作历史记录，未实测项一律 `pending_verification`。**

> **历史记录（0.6.0 / 27B 时期）**：以下计划基线、131072 上下文上限与分阶段验收保留原文；0.6.0 已完成的部分不再重做。当前 Qwen4 追加项见文末「Qwen4 迁移追加项」。

基线：main `aa2c1bc3479c79f8d5d6018ea48b58fabfa41971`，0.5.0。开始时工作区与远端一致且干净。沿用 Apache-2.0、自有配置空模型地址、ZDR 默认和现有 NVIDIA 四组精度验收范围；NVFP4 不纳入测试。没有目标 GPU、Apple Silicon 或 Oryn 权重，不声明真实模型或硬件性能通过。

1. 修改前提交本计划、保留本地基线标签与完整 Git bundle，使用维护者备份存储保存检查点并读回元数据。
2. 审查完整自有代码、关键上游路径及锁定版本接口，记录具体问题与修复。对上游有确切证据的热点做最小、可逆补丁，完整原始源码不裁剪；实验 GPU 补丁保持关闭。
3. 实现一个共享锁保护的准入控制器：固定引擎硬上限内的慢增快降并发/总 token 预算；有限公平队列与老化、长 prefill 限额；资源预约恰好释放一次；信号异常回退静态安全值。Apple seq=1 不改变。
4. 实现动态 Retry-After、明确错误原因与状态指标；输入、队列、首响应、生成和取消均有界。请求不得静默丢弃或截短，流中错误不得冒充成功。压力暂时不足用 429，参数/上下文硬超限用 400，后端故障保留真实错误。
5. 上下文硬上限 131072 token，实际限制取模型与引擎支持值；按实际模板/工具/视觉和输出预算计数。使用真实 tokenizer 接口或明确保守估计，不重复视觉编码；动态调整准入，不假装热改引擎上限。
6. 复用原生 KV LRU/offload 和安全空闲 reset，压力高低水位/冷却与准入联动，不删除在途引用，不将 allocator 预留显存误认为 KV 使用。保留显存 2GiB、host reserve 目标与 ZDR 禁留存。
7. 核对 MTP 指标与热调接口，提供有证据的收益诊断；无安全热调接口则只做建议。检查 Apple 预处理、SSE、取消与内存释放的实际缺陷。保留最近稳定路径和显式覆盖，版本/哈希不匹配时禁止应用补丁。
8. 用无内容 CPU 压力轨迹回放，测试公平性、恢复、防振荡、预算、超时/取消、SSE 故障、ZDR、清理失败、静态关闭基线；运行完整测试、扫描、源接口与真实 MLX 文本/视觉 CPU 烟测，构建并隔离安装 wheel/sdist。
9. 更新 README/配置/审查报告，提交 PR 并检查 CI；按已有授权合并 main，确认精确合并提交 CI，通过后保存源码 ZIP、完整 Git 历史、SHA256 和交付回执到 Drive。

验收分开记录：CPU/软件契约、真实库随机小模型 CPU forward、仍待实际 Oryn/CUDA/Metal 的质量、128K、MTP 及吞吐验证。控制器测量不能替代 GPU 基准。外部资源抢占与原生错误无法由应用层保证零故障。

实现与准确验测范围见 [0.6.0 审查](review-0.6.0.md)；使用与回退见 [自适应服务](adaptive-serving.md)。

## Qwen4 迁移追加项（2026-12-05，计划）

在 0.6.0 既有实现之上，按 Qwen4-35B-A3B 目标追加以下变更；全部为计划/待验证，不声明已完成：

1. **资源账本加入 MambaSpec 状态**：准入与上下文估算除 `ctx × KV/token` 外，再加每并发序列 **≈61.5 MiB（无 MTP）/≈63.0 MiB（MTP=3）** 的 GDN+PLE 状态；`max_model_len × max_num_seqs` 不作为物理显存承诺（源码：`qwen4_exp/nvidia/model.py:1006-1030`、`v1/kv_cache_interface.py:549-575`）。
2. **KV dtype 硬件分层**：SM100 family 才自动 `nvfp4`；**sm89/sm120 回落 `fp8`**；sm120 禁止 Qwen4 NVFP4 KV（`qsa.py:443-451`）。在 `budian/hardware.py`、`budian/config.py` 的校验与告警中按此重写。
3. **native adaptive verification 模型级关闭**，reason `qsa_pending_verification`；保留 MTP 接受率诊断但不当作收益。
4. **MTP 固定 3 drafts + `index_share_for_mtp_iteration=true`**（与 vLLM 官方 recipe 对齐）。
5. **上下文上限迁移**：现行 264K 硬上限对 Qwen4 原生 1M 是瓶颈，需独立变更 + 实机验证后再放开（`pending_verification`）。
6. **offload 覆盖 MambaSpec**，并适配新快照 offload 协议（`prepare_store(trigger=)`、`commit_hits`、`on_step_end`），见 [逐会话 KV 生命周期](session-kv-lifecycle.md)。
7. **四卡可行性**：4080 32GB / 5090 32GB 官方 FP8 装不下（37.0 GiB > 29.8 GiB），必须 4-bit 或换卡；4090 48GB 可 FP8；RTX PRO 6000 96GB 可 BF16/FP8。详见 [四卡硬件矩阵](qwen4-hardware-matrix.md)。

验收仍分开记录：CPU/软件契约、源码级门禁、GPU 实测（`pending_verification`）。禁止把计划项写成已验收。

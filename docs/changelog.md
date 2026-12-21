# 版本与修复记录

当前版本 0.8.0。以下记录开发历史，详细改动见仓库提交。

未发布：许可证由 Apache-2.0 变更为 Apache 2.0 + NO CLAUDE License（ApacheNC-1.0）：保留完整 Apache License 2.0 条款（含专利授权），新增第 10 条排除 Anthropic, PBC 及其关联方、代理与由其运营的自动化系统；普通用户与开发者不受影响，第三方组件许可不变。

下一版本（未发布）：目标模型迁移到 `Qwen/Qwen4-35B-A3B`（MoE 35B/3B、40 层 hybrid、原生 1M、视觉、1 层 MTP）。新增声明式模型 profile（`budian/model_profile.py`，含 Qwen4 事实、recipe 默认挂载、KV/线性状态几何与 `engine_support` 探测）与 `oryn profile` 子命令；`serve` 按 profile 自动挂载 `--trust-remote-code`、`--disable-flashinfer-autotune`、`--attention-config.indexer_kv_dtype fp8`、`--max-model-len -1`（auto_fit_context 时的自动 fit）、`--language-model-only`、目标声明的 `--kv-cache-dtype nvfp4`（仅 SM100 自动，其他架构回落 fp8 并告警）、`qwen4` tool/reasoning parser 与 `mtp`（3 草稿、`index_share_for_mtp_iteration`），并跳过对 QSA 无效的 `--attention-backend`；Qwen4 族级关闭 adaptive verification（`qsa_pending_verification`）。配置新增 `indexer_kv_dtype`、`trust_remote_code`、`disable_flashinfer_autotune`、`vllm_rust_frontend`、`mtp_index_share`，`kv_cache_dtype` 接受 `nvfp4`，`mtp_draft_tokens` 改为可空。vLLM 锁定升级到 `1c6a23c270ec8278efe23a0bdec04487c4718e5a`（含 Qwen4 MoE 支持；已发布 tag 仍不含），规范/补丁契约与工具同步重算。文档新增 [Qwen4 目标模型](qwen4-35b-a3b.md)、[模型事实](qwen4-model-facts.md)、[vLLM 支持取证](qwen4-vllm-support.md)、[硬件矩阵](qwen4-hardware-matrix.md)、[量化路径](qwen4-quantization.md)，并更新路线、配置、验收、MTP、下载与架构说明。**本版本没有 GPU/真实权重实测**：所有容量、可用性与性能结论均为源码级推算或 recipe 声明值，标 `pending_verification`。

未发布后续（2026-12-12，软件/文档复核）：vLLM 锁定快照前移至 `e6cb0014d5d6295c3cd09dc73208b024e8937d7e`（`1c6a23c…` 保留为 `previous_commit`）。[vLLM 升级差异](vllm-upgrade-diff.md) §5 的 8 条 Oryn 集成待办均已在代码中落地并补 CPU/源码证据：MXFP4 属性兼容探测、offloading `trigger`/`commit_hits`/`on_step_end` 接线、`--max-model-len -1`、AV CPU 校验对 Triton 启动器的 pending 处理、`tools/audit.py` 契约、移除 `VLLM_USE_V2_MODEL_RUNNER` 准入依赖，以及 Qwen4 `fp8_e5m2` 的 argv 回落与 preflight 阻断。会话 KV 的 observe 接线补齐 step 协议、ownership/pool 事件、空闲唤醒和 copy observation，并补充 anonymous/prefix 命中/结束释放/reset 事件、多块 CPU chunk 核对与有界 late-observation；全部默认关闭，`enforce` 继续拒绝启动。网关新增内联 Base64 视频输入（MP4/WebM、可选 fps、数量/字节预算、cache-salt UUID 与 multimodal reset），仅 vLLM 路径，不解码视频帧。以上均为 CPU/源码级结果，**没有 GPU、真实权重或性能验证**。新增只读复核脚本 `tools/check_documented_remaining.py`，逐项检查本文档引用的代码符号、测试和补丁是否存在（不运行 GPU）。

0.8.0：新部署采用独立 systemd 监控，推理退出后仍可查看状态。增加保留环境与模型引用的发布清单、候选最小生成检查、维护窗口切换和失败回退，以及持续 CPU/进程故障验测。说明见 [独立监控与受控发布](releases-and-monitoring.md)及[本轮审查](review-0.8.0.md)。

0.7.0：补齐无人值守部署入口、独立监控恢复、后端连续健康检查恢复及启动配置摘要。面板显示监督阶段、实际上下文和默认配置，支持首次启动选择身份注入；修复模板文件与旧 tokenizer 模板混合判断的问题。部署说明见 [无人值守服务](unattended-service.md)。

0.6.2：提供正确保留 incomplete 的同步/异步 SDK 收尾方法；修复 GPU 烟测遗漏生产 MTP CPU 优化环境设置，增加仅四组、独立进程、首失败停止的 smoke 协调工具。补做云端原始字节 SHA256 与历史恢复验证。[说明](response-client-and-matrix.md)与[剩余项清单](remaining-closure-0.6.2.md)区分软件闭环和仍缺硬件/权重的验收，不修改 SDK 全局协议或宣称 GPU 通过。

0.6.1：按[疑点清单](audit-findings-0.6.1.md)核实后修复 Responses SDK 严格协议、错误和截断状态；有界流解析、分片收集后单次合并及即时释放。新增可重复源码/完整历史恢复工具、制品目录选择、全部 sdist Python 工具字节校验、真实 OpenAI SDK/HTTP 与合成故障回放。[功能验收矩阵](feature-acceptance.md)区分 CPU、源码契约和硬件待测；[操作说明](delivery-verification.md)。这些 Python/CPU 结果不是 GPU 提速或主模型验收。

0.6.0：统一自适应并发/token 预约、有限公平队列、动态 Retry-After、长 prefill 限额、KV/物理资源联动和鉴权数值状态；128K 硬边界不静默截断。新增可逆上游 CPU MTP 单步数学优化与哈希门禁，保留实验 D2H 关闭。修复请求总期限、流中失败标识、Apple 原生超时与图片分配异常清理；保存最近就绪配置并可恢复至新文件。CPU 回放/烟测不代替 GPU 性能、模型质量或 128K 验收。

0.5.0：补齐 Apple MLX-VLM 图片后端；分块 Base64 校验、请求内重复图解码复用、单次 processor 与扩展 token 预算、原生视觉 prefill、图片/帧/像素限制及 ZDR 清理。修复 processor 参数兼容和流式交接取消问题。NVIDIA 图片数量预算同步；未验证 GPU 吞吐或真实视觉质量。

0.4.0：增加 Apple Silicon/MLX 文本后端、平台可选依赖、统一内存预算、取消/清理与进程监控；新增默认关闭、SM120 专用、精确哈希校验和可回退的原生 MTP 置信度 D2H 上游补丁。Apple Metal、私有权重及补丁 GPU 表现未验证。

0.3.12：面向 5090 云实例，去除纯文本请求多余的视觉 ZDR reset，CPU KV 在启动时立即建立资源准入状态，MX 转换误差统计分块以减少 FP64 临时内存；增加 SM120 CUDA 版本计划和受约束编译预检。编码和内核选择顺序不变，不宣称 GPU 加速，NVFP4 仍不参与验测。

0.3.11：Blackwell 推荐顺序为 NVFP4 优先、标准 FP4／MXFP4 回退；预留 NVFP4 原生加载、sidecar 元数据识别及必要 loader 参数，保留原生缩放和打包。NVFP4 不进入测试与验收范围，GPU 验测工具明确排除；原有四组精度、MX 插件、MTP 默认和上游源码不变。

0.3.10：复审全部自有代码，修复 MX 溢出产物发布、其他 FP8 格式缺少缩放时被误转型、重复 serve 覆盖配置、状态/进程清理、错误评测成功、缓存 readiness、非法 Unicode 和 Responses strict 边界；增加可重跑的 1,200 组请求组合检查及三份上游归档校验。见 [本轮报告](review-0.3.10.md)。

0.3.9：全代码审查，修复 vLLM 默认未注册缓存 reset 接口、超大整数请求/配置、验测脚本误导入旧包、动态 MTP 调优候选冲突、构建跳过测试及源码恢复覆盖风险。保留完整上游，未宣称 GPU 提速；见 [完整报告与性能判断](review-0.3.9.md)。

0.3.8：按新目标主力维护 Blackwell，新增 CPU KV 原生卸载、自动容量预算、全局分层周期、压力保护与故障测试。周期策略经用户同意替代逐会话精确计时，见 [方案说明](blackwell-host-kv.md)。

0.3.7：开启 MTP 时默认使用原生自适应验证，提供固定验证关闭选项、V2/完整 CUDA Graph 配置、成本采样上下文、状态与证据绑定。见 [MTP 自适应验证](mtp-adaptive-verification.md)；CPU 检查不等于 GPU/模型验收。

0.3.6：全面代码审计，修复打包权重误转换、服务生命周期、模型配置切换、畸形请求/响应和报告留存问题，补齐转换安装依赖及严格 CPU CI。实际覆盖与尚缺能力见 [本轮报告](review-2026-10-25.md)。

0.3.5：下载前检测 HF／MC 连通性，默认优先 HF、网络不可用时尝试已配置的 MC 镜像；成功后保存下载路径和 HF 固定 commit。主模型仓库和权重路径的默认值改为空字符串，训练完成、真实地址确定后再填写。

0.3.4：项目正式命名为 Oryn AI CLI，Python 分发包为 `oryn-ai-cli`；新增 `oryn`、`oryn-bench`、`oryn-eval` 命令。旧 `budian` 命令、`budian` Python 命名空间、配置路径和 `budian_mx` 量化标识保留，已有模型与配置无需因更名转换。升级和历史说明见 [更名记录](oryn-name.md)。

0.3.3：补齐 Apache-2.0 授权、第三方许可证与中文参考译文，以及 [完整运行说明](getting-started.md)、[授权与仓库公开说明](licensing-and-repository.md)。本版仅调整授权、文档和打包元数据，推理实现沿用 0.3.2。

0.3.2：审查并修复 Ada SM89 / RTX Blackwell SM120 专项策略的输入量化标记和预处理权重缓存兼容性问题。其他架构策略保留。这里交付的是架构适配与未验证的调优策略，没有已证明的性能提升。见 [本轮审查](review-0.3.2.md) 和 [官方文档依据与实现](rtx-architecture-optimization.md)。

0.3.0 基础功能：本地 vLLM 推理控制层、显式 FP8/LoRA/MX 转换工具和默认宽容的 OpenAI 协议适配。按本次要求交付**编码、CPU 测试与代码审计**；未做主模型或 GPU 性能验收，不以缺少实机阻塞软件交付。

主模型尚未完成训练，仓库 URL／Repo ID 及权重路径预留为空。不自动替换基座、推断未知 FP8 scales，或照搬其他模型的量化排除表。完整上游 vLLM 源码保持未修改，其他显卡/平台代码保留。

# Oryn 项目文档

> **当前目标模型：Qwen4-35B-A3B（2026-12-05）**。旧的 27B/FP8 时期数字与验收结论只作历史记录；Qwen4 相关来源见下表 qwen4-* 系列，未实测项一律 `pending_verification`。

当前代码版本 **0.8.0**（以 `pyproject.toml` 为准）。项目宗旨与“30 秒快速启动”以根目录 [README](../README.md) 为入口。

## 当前使用与设计

| 文档 | 内容 |
|---|---|
| [安装与运行](getting-started.md) | Linux 环境、CLI、认证、后台管理和排障 |
| [全部配置参考](configuration.md) | 每个配置字段的默认值、用途与覆盖方式 |
| [自适应服务](adaptive-serving.md) | 并发/token 预约、公平队列、429、KV 联动、状态和配置恢复 |
| [Apple Silicon](apple-silicon.md) | 原生 MLX 图文后端、平台选择、统一内存、取消、ZDR 与首版能力边界 |
| [本轮计划与目标](adaptive-serving-plan.md) | 修改前提交的目标、实施顺序和分阶段验收 |
| [MTP 上游补丁](../upstream/patches/README.md) | SM120 显式实验开关、原始源码保留、补丁校验/应用/撤销 |
| [模型下载](model-download.md) | 空模型地址、HF 优先、MC 备用、版本与校验 |
| [权重转换](conversion.md) | 实际张量配方、FP8 scale、LoRA/MTP、MX 编码和原子发布 |
| [NVFP4 推荐与兼容](nvfp4-compatibility.md) | NVFP4 优先、标准 FP4 回退；不纳入四组测试与验收范围 |
| [架构与边界](architecture.md) | 控制层、真实模型映射及容量计算原则 |
| [Blackwell 与 CPU KV](blackwell-host-kv.md) | 维护目标、固定池、全局回收、2GiB 准入保护及四轮验收 |
| [AutoDL 5090 优化](autodl-5090-optimization.md) | 32GB/90GB 基准、CUDA 上限、ZDR 热路径和分块统计的 CPU 证据 |
| [架构专项依据](rtx-architecture-optimization.md) | NVIDIA 文档、SM120 选择条件及 Ada 历史策略 |
| [Qwen4 模型事实](qwen4-model-facts.md) | Qwen4-35B-A3B 的 HF 事实、权重/分片、tokenizer 与协议（历史 27B 目标的替代） |
| [Qwen4 的 vLLM 支持取证](qwen4-vllm-support.md) | 注册/config/MTP/attn/MoE/量化/解析器证据（含 §11 本地快照实测更正） |
| [Qwen4 四卡硬件矩阵](qwen4-hardware-matrix.md) | 4080/4090/5090/RTX PRO 6000 能否跑、必须量化、上下文算式与代码门禁 |
| [vLLM 升级差异](vllm-upgrade-diff.md) | 从 `ecd1e125` 到 `1c6a23c` 的 Oryn 集成面差异与待改项 |
| [MTP 自适应验证](mtp-adaptive-verification.md) | 默认 AV、固定路径、V2/CUDA Graph 与证据 |
| [API 与留存](getting-started.md#兼容-api缓存与本地决策) | OpenAI 子集、ZDR、429、决策超时放行 |
| [本地决策真实 CPU 记录](gpu-and-local-decision.md) | OpenJev/decider 来源、已知误判与时延边界 |
| [备份与恢复](backup-and-restore.md) | GitHub、维护者备份、哈希校验和恢复命令 |
| [许可证](licensing-and-repository.md) | ApacheNC-1.0、自有与第三方授权、私有转公开 |
| [项目宪法](constitution.md) | 长期宗旨和执行精神 |

## 当前审计与交付

| 文档 | 内容 |
|---|---|
| [2026-11-22 阶段交付说明](delivery-2026-11-22.md) | RTX 5090 首轮 NVFP4 实测、交付基线、未验收项与复验流程（正式文档 ORYN-DEL-2026-11-22-01） |

- [0.6.2 剩余项闭环](remaining-closure-0.6.2.md)、[审查报告](review-0.6.2.md)、[SDK 收尾和四组烟测](response-client-and-matrix.md)：软件兼容、生产/验测策略一致与云端字节验证；硬件验收仍按实际状态。

- [0.6.1 疑点清单](audit-findings-0.6.1.md)、[审查报告](review-0.6.1.md)、[功能验收矩阵](feature-acceptance.md)、[交付恢复流程](delivery-verification.md)：按证据集中修复、真实 SDK 和完整源码/历史恢复。

- [0.6.0 实现与全代码审查](review-0.6.0.md)：统一自适应控制器、可逆 CPU 上游补丁、异常恢复、回放与未验收项。

- [0.5.0 图片专项优化与审查](review-0.5.0.md)：真实小视觉模型 CPU 路径、可核验的工作量/内存优化及未验收项。
- [图片使用与优化说明](vision-optimization.md)：格式、限额、NVIDIA/Apple 差异、processor 兼容和缓存语义。

- [0.4.0 实现与审查](review-0.4.0.md)：Apple 首版、真实 MLX CPU 烟测、上游补丁状态机与未验证项。

- [0.3.12 部署优化与审查](autodl-5090-optimization.md)：本轮改动、CPU 实测口径和 CUDA 检查边界。
- [0.3.11 推荐与加载接入审查](review-0.3.11.md)：新增代码的静态审查与原有软件回归；NVFP4 本身未测试。
- [0.3.10 全代码复审](review-0.3.10.md)：本轮修复、原始证据、范围和未验证项。
- [0.3.9 优化与性能判断](review-0.3.9.md)：实际改动、生效条件以及为什么没有提速百分比。
- [Linux 构建记录](linux-build.md)：0.3.9 的原生 vLLM 编译尝试；当时 CUDA 预检阻塞，CPU 编译未完成。0.3.10 Python 包另有本轮安装检查，不把旧记录当新版本二进制。
- [告警人工处置](audit.md)：Bandit 原始记录与处置依据。
- 当前交付包在 `delivery/0.6.2/`，既有版本包原样保留；构建/审计工具在 `tools/`，CI 在 `.github/workflows/cpu-audit.yml`。

`docs/audit-*/`、旧版本交付说明、`validation.md` 和早期报告保留当时事实，日期与版本不同，不代表当前默认配置或 GPU 验收。GPU 实测已开始：RTX 5090 首轮 NVFP4 加载、8K c18 与 53.8K 容量边界见 [交付说明](delivery-2026-11-22.md)；MTP 配对、Ultra、完整 64K 和 5090 VLM 仍未验收，不能依据任一 CPU 报告推断这些结论。

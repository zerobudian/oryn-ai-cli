# Oryn 35B A3B：Blackwell 与 CPU KV（2026-10-30）

当前主力支持目标为 Blackwell，推荐 RTX 5090（32GB）或 RTX PRO 6000 Blackwell；PRO 5000 按真实显存评估。不再维护 Ada 专项优化，auto 在 Ada 使用 portable 上游默认，运行期不选择本项目 SM89 kernel override。保留完整上游源码和历史实现，不人为封锁其他显卡。Ada 没有原生 FP4 算术不等于不能用 W4A16 存储和计算；退出维护是产品选择，不是声称所有 4bit 路径均不可用。

模型路线：官方 Qwen FP8 基座、BF16 LoRA；先 Q/K/V/O、FFN，最后 MTP。发行权重目标为 FP8 与 FP4，不发行完整 BF16 模型版；BF16 仍保留用于 LoRA、敏感层、激活或 KV。不能删除这些 BF16 数学路径。FP4 QAT 产物究竟是 MXFP4、NVFP4 或其他 scale/packing 必须按最终权重确认，不靠文件名转换。训练、视觉/长上下文验收及公网试用属于用户/zcode 后续工作，当前没有真实模型 URL。

## 已编码：原生 CPU KV 缓存池

本轮接入 vLLM OffloadingConnector，真正传入 CPU 池容量与 LRU/offload_prompt_only=false；上游执行块传输和命中回载。本轮没有 GPU，尚未证明该路径在私有混合状态架构/MTP/量化组合上运行成功。

```bash
oryn config set retention kv
oryn config set cpu_kv_cache_gib null  # 自动预算；0 为关闭，正数为固定 GiB
oryn host-kv-plan
oryn start
```

预算取 cgroup v2/主机实际内存约束、MemAvailable、/dev/shm 的最小可用容量：最多总 RAM 的一半，保留默认 8 GiB 主机余量，使用最多 80% 空闲 shm。低于 1 GiB 或固定值超限直接报错。原生 CPU 池使用 shm，不将 30+50GB 本地磁盘当成 RAM；容器 shm 太小须单独扩容。本轮不启用磁盘 KV 层。

开启后启动 GPU 利用率上限同时受用户设定、90% 总显存、实际可用显存减 2 GiB 约束。服务每最多 5 秒监测一次 GPU/RAM 压力；低于 2 GiB 空闲、GPU 使用超过 90%、主机可用内存低于余量/10% 或监测失败时关闭新请求准入并返回 429。空闲后清理本地与 connector 缓存，不等 TTL。上游 LRU 正常处理池内逐块容量驱逐。

这是启动预算加周期性准入保护，不是系统级显存硬配额；外部进程仍可能在两次检查间分配显存，不能保证永不 OOM。CPU 池是启动预分配，逻辑驱逐不等于归还已固定 RAM 给操作系统；主机压力持续时需停止/重启为更小的池。

ZDR 禁止启用跨请求 CPU KV；不会擅自把 ZDR 改为 kv。现有缓存全局清理必须 reset_external=true 才能清 connector，且成功后轮换隔离盐，避免旧缓存继续使用。监控和日志不持久化用户提示或 KV。

## 未实现：逐会话热/温分层 TTL

用户提出的精确策略仍是目标：每个 KV 会话 GPU 空闲 600 秒后降级 RAM、RAM 空闲 1800 秒后删除、命中迁回、运行时按实际压力逐个驱逐。**本轮不是该完整机制。** 原生 connector 是即时块存储与 LRU，并非按 10 分钟才迁移；项目现有 TTL 是全局排空/清理，不能冒充逐会话计时。这里没有加入无效 TTL 字段来宣称实现。

要完整落地，需要 vLLM scheduler/connector 对逐块引用、异步传输完成、混合 attention/SSM 状态、会话生命周期的协议；不能在网关只更新一个“GPU/RAM”标签，或对在途块直接释放。拿到真实模型后才能验证各类状态是否都能复用。当前 CPU KV 功能默认关闭，精确 TTL 尚未完成，不建议把它当作完整热 KV 方案生产发布。

30 份 128K 不是承诺容量。缓存按全模型 KV/状态与量化实际字节计算，不按 A3B 激活参数估算；完整历史也可能只有部分前缀块命中。90/100GB RAM 和 32GB VRAM 未必足够。

## 四轮验收矩阵（均未执行）

| 权重 | KV | 必测 |
|---|---|---|
| FP8 | BF16 | 视觉、大海捞针、烟测/基准、原生与自适应 MTP |
| FP8 | FP8 | 同上，并核查 KV scale/质量 |
| FP4 | BF16 | 同上，并对照 FP8 权重误差 |
| FP4 | FP8 | 同上，并分离权重与 KV 的损失 |

保留原生固定 MTP 和默认自适应验证的关闭/开启对照。出现问题应先保留不含用户内容的环境、版本、错误类型与性能记录，再用固定 MTP或关闭 CPU offload 的同权重 vLLM 对照；不能自动回退到明文请求日志，或把新格式权重交给不支持的旧 vLLM。

## DeepSeek 源码调研

已查看 [DeepInfer README](https://github.com/deepseek-ai/DeepInfer/blob/main/README.md)和[置信度 MTP 变长调度](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py)。其公开实现针对 DeepSeek 的特定模型/运行时，不能直接套到 Qwen 的注意力与 KV 布局。本项目继续复用已接入、经过 CPU 数学/配置审计的 vLLM AV；没有复制未经适配的 DeepSeek kernel，也没有新增其性能收益声明。[FlashMLA](https://github.com/deepseek-ai/FlashMLA)的新 KV 格式同样不能与我们的普通 FP8 KV 混同。

## 本轮代码审计

128 项 CPU 测试通过、零跳过；包含预算边界、ZDR 冲突、GPU reserve 计算、真实传递的 connector argv、运行期压力及外部缓存 reset 请求检查。原有 MTP 动态验证与其 3 组上游 CPU 数学检查继续通过。Ruff/字节码/源码契约通过，Bandit 无 HIGH，保留 12 LOW/3 MEDIUM 原始记录。

新增 subprocess 告警为固定 argv 的 nvidia-smi 调用（无 shell）；/dev/shm 告警对应只读容量检查，不是在公共目录创建不安全临时文件。其他既有告警处置见 audit.md。证据在 docs/audit-blackwell-host-kv/。测试使用 CPU、合成显卡容量和 mock transport，**没有执行真实 GPU→RAM→GPU KV 搬运**。

当前 PR 是部分实现：Blackwell 默认和受控原生卸载入口可审查，精确热温 TTL 与运行时可伸缩内存池仍缺失；不得据此称完整交付或未经 GPU 验收直接生产发布。

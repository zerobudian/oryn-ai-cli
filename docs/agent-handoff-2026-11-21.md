# Oryn AI CLI — Agent 交接文档
更新：2026-11-21（用户时区 Asia/Shanghai）。请先读本文件，再读实际 Git 状态；本文不替代工具结果。

## 1. 下一位 Agent 首先需要知道

项目是长期运行的本地推理 API 后端，用户日常通过 API 与仪表盘使用，不是 Agent 工作流或网页聊天产品。私有仓库 https://github.com/zerobudian/oryn-ai-cli ，默认分支 main。自有代码 Apache-2.0，第三方原许可证、原始归档全部保留。

已交付软件版本 0.8.0，功能基线 main 0c18c714e17200bb5b1bf3a8e098c8bbcbce6a6d；PR #19 已合并，该精确提交 CI 三作业成功：
https://github.com/zerobudian/oryn-ai-cli/actions/runs/44770623345

本次交接整理在这一基线上补充遗漏回归测试、当前状态和用户提供的性能报告；运行时功能没有因此新增。交接整理的最终 main 提交、CI、包 SHA256 和云端文件以配套交付回执为准，不要拿旧基线 SHA 冒充最新提交。

用户最新顺序：
1. 先核对已完成但未提交/合并/交付的内容并收尾。
2. 单独提供详细交接文档和完整 Git 库，让另一位 Agent 不依赖旧聊天也能继续。
3. 随后继续精确 KV 生命周期的实现、审计、修复和交付。
4. MTP 性能报告已经由用户提供，不需要暂停 KV 等报告；它不是本项目独立复测结果。

**精确逐会话 KV 尚未实现。** 本轮读取了真实固定上游接口，尚未编写新 session adapter、后台 sweep、GPU 驱逐或 CPU TTL 代码。现存全局周期不能换名字就称为完成。下面的 KV 方案是研究记录与实施建议。

## 2. 授权、工程原则与最新产品约束

- 用户已授权必要的自主编码、修复、CPU 审计/测试、PR、CI 后合并 main、本地 Git 保存及既定 Google Drive 备份。常规步骤无需反复确认。发布到公网、改变仓库可见性、发消息或上传模型/凭据不在此授权内。
- 先观察当前状态，不覆盖其他人的工作；保留所有原始源码、许可证、其他 GPU 的成熟上游路径与一键回退。主 Agent 对最终结果负责。
- 没执行工具不能声称执行；区分源码检查、合成引擎、实际 CPU 小模型、实际 GPU/真实 Oryn 权重。不能声称消除所有未知缺陷。
- 模型目标为千问 27B、原生 MTP；用户最新报告写 Qwen3.8-27B-INT4，仍需最终 config、权重、Revision 与准确量化元数据核实。仓库 URL/Repo ID/Revision 默认保持空，不猜地址、不替换模型。
- 新模型权重方向为 INT4 与 FP4。4090/Ada 走 INT4；5090/Blackwell 走 FP4。现存 FP8 权重兼容保留，停止为目标模型新增 FP8 权重优化。BF16 可用于激活/敏感层，不再要求发行完整 BF16 模型。
- KV 只用 BF16 或 FP8，不能新增 FP4 KV。NVFP4 仅原生兼容预留/推荐，未纳入正式四组验收；不要扩展本轮测试范围。
- 当前正式矩阵已经是 INT4/MXFP4 权重 × BF16/FP8 KV 四组，见 examples/acceptance-matrix.json 和 tools/validate_matrix.py。旧历史文档中的 FP8 权重矩阵不再代表新目标。
- 上下文最新目标为 264K，即 270336 tokens；不是旧 26.4K 或 128K。有效上限仍受真实模型、位置编码、引擎与显存约束。不得自动改 RoPE 或宣称质量通过。
- 主要压力目标为 4090 48GB 魔改/vGPU 规格、27B 稠密 INT4、32 并发；48 为扩展目标，不承诺所有请求长度都能同时运行。AutoDL 5090 32GB/约 90GB RAM/25 CPU/30+50GB 磁盘仍是另一目标设备。
- CUDA 默认兼容边界为 12.8–13.0，保留显式 13.x override 语义；不因修改策略破坏已有用户配置。
- OpenJEV 已移除，禁止恢复。旧配置 openjev_06 显式报错。现存可选 decider 默认关闭；ZDR/旧 kv 与 Ultra 禁止开启。原始归档/历史许可证保留不等于恢复运行集成。
- ZDR 允许 GPU/RAM KV，禁止请求内容、token 序列、图片或其内容哈希落盘。无内容性能统计/运行状态允许写盘。不要为优化强行开启日志、跨请求图片特征或磁盘 KV。
- Standard 与 Ultra 共享基础优化，区别在资源余量和调度恢复策略。以当前真实请求数区分单请求低延迟、多请求吞吐，不能看 max-num-seqs 就认定多请求。没有接口的引擎参数不伪造热修改。
- 服务默认 API 127.0.0.1:6006，监控 127.0.0.1:8008。监控不要求浏览器 API key，公开只读、不携带内部密钥。保留用户认可的深色配色、克制卡片与多曲线，避免无关 UI 重设计。
- 本轮用户优先软件/CPU 验证；没有实际 GPU/模型/nvcc/Apple Silicon，不声称 CUDA/Metal 编译、264K 质量、MTP 加速或生产稳定性通过。

## 3. 已完成、已合并与交付证据

| 能力 | 现状及重要边界 | 入口/证据 |
|---|---|---|
| 模型入口 | 本地目录、用户自定义 HF/ModelScope，HF 优先探测后 MC；官方 Oryn 地址空 | repository.py、model.py、service_profile.py |
| 通用协议 | OpenAI Chat Completions、Responses、Anthropic Messages；另有原始 Completions | gateway.py、responses.py、anthropic_messages.py、compatibility.py |
| 协议边界 | Responses 无状态，previous_response_id 不支持；工具由客户端执行；不冒充不具备的能力 | docs/response-client-and-matrix.md、协议回归 |
| 宪法注入 | 默认开启，位于 API 系统指令前；每请求真实 UTC；政治中立句恰好一次，时区指导紧随时间 | constitutional_prompt.py、tests/test_constitutional_prompt.py（以实际文件名核对） |
| 264K 拟合 | 新建 vLLM 配置使用原生启动拟合，读取引擎实际容量；显式旧配置不擅自覆盖 | runtime.py、worker.py、docs/next-phase-roadmap.md |
| 自适应准入 | 有界公平队列、sequence/token 预约、长 prefill 限额、迟滞/冷却、取消、动态 Retry-After；400/429/5xx 分清 | admission.py、gateway.py、docs/adaptive-serving.md |
| Standard/Ultra | 默认余量、前端上限与恢复步长不同；实际执行仍是上游连续批处理 | modes.py、docs/standard-ultra.md |
| 原生 MTP | 结构自动探测、原生 AV 与在线接受估计、显式覆盖；没有通用“每请求热切关闭 MTP”的保证 | speculation.py、docs/mtp-adaptive-verification.md |
| MTP CPU 小优化 | 固定哈希、仅满足 all-SM120 等条件的单步 CPU 算术省略；不是新 CUDA kernel | av_cpu.py、patches/av-cpu-costs.json |
| NVIDIA/量化 | Ada INT4 与 Blackwell FP4 调度候选，原生 kernel 决策；格式/scale/packing 分别核对 | int4.py、rtx_policy.py、vllm_quant.py |
| Apple | 文本 MLX-LM、图像 MLX-VLM，CPU 随机 tiny forward 已验；Metal/真实 Oryn 未验，单任务及功能限制保留 | mlx_backend.py、mlx_vision.py、docs/apple-silicon.md |
| KV 现有能力 | 上游 prefix LRU、明确会话隔离盐、原生 CPU 池/回载、全局周期与空闲 reset | host_kv.py、backend_cache.py、gateway.py |
| KV 不具备 | 尚无逐会话命中重置、精确 GPU 10min 后 RAM 30min 的完整物理迁移回收 | docs/zdr-memory-kv.md |
| API/后端保护 | 同模型/配置有限恢复、健康检查、停止旧设备进程、避免重放输出与工具副作用 | worker.py、recovery.py |
| 独立监控 | 0.8 新 systemd 部署双单元，无 PartOf/BindsTo；推理监督器退出后面板可继续访问 | systemd_unit.py、dashboard.py |
| 升级回退 | 保留 Python 环境/模型引用、清单漂移校验、候选最小生成、维护窗口切换、失败/中断恢复、重复激活保护 | deployment.py、docs/releases-and-monitoring.md |
| 发布限制 | 单卡维护可中断 API；原环境需保留；包版本不是二进制备份，权重仅 size/mtime 与元数据哈希 | 同上，weights_content_hashed=false |
| 统计 | 有 usage 的成功 token、流式 TTFT、均值/最近 P50、资源采样、原生计数窗口峰值、MTP 计数接受率 | performance.py、dashboard.py |
| 未完成统计 | GPU Time、真正瞬时 GPU 吞吐峰值、跨实例汇总未实现；窗口峰值含 cached 输入，不是 GPU 计算吞吐 | docs/dashboard.md |
| 源码/许可证 | 三份原始上游归档完整；可逆补丁工具与哈希；Apache-2.0 和所有原第三方许可证保留 | upstream/、LICENSE、NOTICE、THIRD_PARTY_NOTICES.md |
| 最近交付 | 0.8 wheel/sdist、源码 ZIP、完整 bundle、SHA 与回执均交付；云端检查为元数据 | docs/review-0.8.0.md、独立回执 |

0.8.0 已执行 393 个 CPU 测试，0 失败/错误/跳过；Ruff F/E9、Bandit（HIGH=0，LOW/MEDIUM 仍有原始处置）、固定上游合同、CPU 数学与缓存 handler 检查通过。最终 wheel/sdist 的隔离安装检查为 40 项、比较 49 个代码模块。

两类持续故障测试各实际运行 600 秒：
- ASGI：4341 轮；FD 7→7，RSS 增长约 2.30MiB；最终预约 0、ZDR 请求文件 0。
- Linux 进程/套接字：600.58 秒，8500 个非流式 HTTP 调用（检查 200/429）、2125 次流取消；后端、监督器、监控各强杀 8 次，清理后自有进程 0。
- 合成推理后端，驱动模拟服务管理器清理/重启；不是实际 systemd 开机、真实 CUDA 迁移或 GPU 吞吐证据。
- 原始记录在 docs/audit-0.8.0/。该轮源码恢复逐文件检查 547 项与 3 个原始归档，Git fsck/bundle 通过。

本次交接另补 OpenJEV 旧配置拒绝测试，本地完整审计实际通过 394 项测试（0 失败、错误、跳过），Ruff F/E9、Bandit HIGH=0、原始归档、请求边界和固定上游接口/CPU 数学检查通过。原始摘要见 audit-handoff-2026-11-21/summary.json；最终 main 提交的 CI 仍须独立核对。

## 4. Git 遗留工作核查与保全

检查时主工作区干净、无 stash、无开放 PR。全部原有本地/远端分支尖端均已是功能基线 main 的祖先；不是看到分支名字还在就说明功能未合并。PR #1–#19 均为已合并记录。

四个原工作区：
- /workspace/budian-ai：生产主线与本次交接。
- /workspace/oryn-main-constitution：干净，旧提交已合并。
- /workspace/oryn-main-gpu-docs：干净，旧提交已合并。
- /workspace/oryn-main-no-openjev：发现 20 文件 staged/unstaged 旧现场，已原样提交为归档 2bb5aeb，并推送 archive/legacy-openjev-worktree-20261121。

**归档分支不能直接合并 main。** 它保留旧时点代码，其中很多功能已被主线后续改动替代；整批合并会回退端口/上下文/文档及第三方说明。本次仅提取当时遗漏的旧 OpenJEV 配置拒绝回归测试。归档分支不是可部署候选，不宣称其旧代码通过当前测试。

原 staged 与 unstaged 的 patch 在本次交接配套 preflight 附件中保存；归档提交保存最终代码现场。完整 Git bundle 用 --all 保存所有可达 refs，包括这一归档，主分支始终单独确认 CI。

不要删除旧工作区、reset 用户修改、把历史实验分支自动开启，或把“保存进 Git”误当“已经通过检查可以部署”。

## 5. 目录地图与事实来源

优先读取：
- README.md：项目宗旨在前、快速启动、能力与限制、变更在后。
- docs/review-0.8.0.md：最近审计与已执行范围。
- docs/releases-and-monitoring.md、docs/unattended-service.md、docs/dashboard.md。
- docs/zdr-memory-kv.md、docs/standard-ultra.md、docs/adaptive-serving.md。
- docs/next-phase-roadmap.md：当前 27B/264K 路线。
- docs/redesign-source-review.md：具体上游接口结论，不是全部源码审计证书。
- docs/performance/user-mtp-report-2026-11-13.md：用户提供的性能表与可核查边界。
- docs/handoff-preparation-2026-11-21.md：本次保全与收尾顺序。
- docs/upstream-lock.json、upstream/SOURCES.json：真实固定源，不依赖不存在的仓库根 upstream-lock.json。

主要模块：
- cli/config/runtime/worker：参数、配置、预检/实际启动、进程生命周期。
- hardware/cuda_compat/optimization/rtx_policy/int4：设备、工具链、候选与手动覆盖。
- service_profile/protocol/constitutional_prompt：生效配置、parser/template、系统注入。
- gateway/admission/request_budget：请求、预算、队列、取消、清理与重试建议。
- host_kv/backend_cache：原生池预算与全局代次、鉴权 cache-only 桥接。
- deployment/credentials/systemd_unit/recovery：发布、私有凭据读取、独立单元、恢复。
- performance/metric_labels/dashboard：统计口径、标签、新鲜度、只读 UI。
- speculation/av_cpu/upstream_patches：MTP 选择、哈希门禁、最小源码补丁。
- conversion/vllm_quant/vllm_plugin/rtx_kernels：显式权重转换与混合精度，不能把 AWQ/GPTQ qweight 当普通 FP8/BF16 转换。
- responses/response_client/anthropic_messages/compatibility：协议适配与完整/不完整/失败的流收尾。
- mlx_backend/mlx_vision/vision：实际文本/图像路径及输入预算。

历史文档保留旧日期与旧目标。不要从旧 35B、128K、FP8 权重矩阵或“监控随监督器关闭”的历史描述反推当前能力；也不要把新版目标误写成已经通过 GPU 验收。

## 6. KV：精确源码调研结果（未实现）

固定 vLLM commit：
ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77

完整源码归档：
upstream/archives/vllm-upstream.tar.gz
SHA256 3f2d06f90277e4f512bf12b7ef49702a7d58ded9583544dbe8a7100c623bd435

当前主机只读解包路径：
/workspace/vllm-source/vllm-ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77
其 AGENTS.md 需读取。这里没有为它创建官方上游 PR；本地适配不等于向 vllm-project/vllm 贡献已经符合其贡献政策。

已经实际查看的接口：

| 上游接口 | 源码确认的事实 | 对 KV 实施的含义 |
|---|---|---|
| kv_connector/factory.KVConnectorFactory | 支持 kv_connector_module_path | 可以研究 out-of-tree connector，保留原始源码 |
| kv_offload/factory.OffloadingSpecFactory | 支持 spec_name + spec_module_path | 可研究继承原生 CPU spec/manager |
| v1/base.KVConnectorBase_V1.bind_kv_cache_manager | 绑定后调用 bind_gpu_block_pool | connector 可在 scheduler 侧取得真实 pool，不需要从网关直接碰 allocator |
| v1/core/block_pool.BlockPool.evict_blocks | 按 block IDs 删除 prefix hash；不自动减少活跃引用，且可对 active block 去 hash | 必须自己先排除活跃/在途块，再调用原生入口；不能认为调用本身保证所有安全条件 |
| block_pool.cached_block_hashes_by_block | 一个物理块可有多种 partial/full hash | 要处理别名、分组、块 ID 重用和代次，不能只记一个 ID |
| block_pool.touch/free_blocks | 原生 ref_cnt 与 free queue 管理 | 不能重复递减引用或把 expiry 当“归还物理显存” |
| cpu/manager.CPUOffloadingManager | prepare_load 到 complete_load 保持读引用；写 pending 有专门状态；pool/free-list/evictable 计数必须同步 | TTL 与 pressure 清理只可移除安全无引用且无写 pending 的 chunk |
| cpu/policies/lru.LRUCachePolicy | chunks/ref_cnt、mark_evictable、remove、lazy heap 共同维护 | 不能只删 policy 字典就算释放完成 |
| offloading/scheduler._create_req_context | 从 request.kv_transfer_params 构造 ReqContext；req_id 是请求 ID，不是客户端会话 | 需加入经网关生成的私有会话映射；不要直接把 req_id 当会话 |
| offloading/scheduler | 支持 hybrid/Mamba/SlidingWindow/MTP 分组、partial tails、异步作业 fencing | 复用其存储与复制，不自行假设标准 attention 布局 |
| offloading/scheduler._build_connector_meta | 作业构造/finished 回调后调用 manager.on_schedule_end | 可研究 scheduler 串行安全点，不能在任意后台线程直接逐块删除 |
| offloading_connector.request_finished_all_groups | 提供多组块生命周期路径（实施前复核具体签名） | 捕获完整归属与安全结束，不只看 HTTP 响应返回 |
| v1/engine/core.EngineCore.__init__ | 加载 general plugins | 可研究哈希绑定的运行期 hook；注意循环导入与多进程角色 |
| EngineCoreProc._handle_client_request UTILITY | 在 engine 入口根据方法名调用 utility | 有机会把周期 sweep 放入真实 engine 调用序列；必须核对 async scheduler 并发边界 |
| v1/engine/core_client.call_utility_async | 支持 engine utility 请求 | 可研究私有后端定时触发，而非公开任意 RPC 路由 |
| Chat/Completion protocol.kv_transfer_params | 参数可进入 SamplingParams 的 extra_args | 内部会话标记可传递，但需覆盖/校验客户端同名字段、防泄露 |

当前 gateway 用服务器启动私钥 HMAC 派生 cache_salt；相同显式 X-Budian-Session 可复用，无头/空头每请求隔离。原明文会话不写盘；不是用户身份认证。用户仍须携带完整对话历史。

当前 CPU 池由 CPUOffloadingSpec 原生 eager offload 保存副本，GPU 到期时不是才第一次发生 D2H。CacheCycles 是 GPU/CPU 全局 generation 周期，CPU 整代上限旧语义约 30min，不是逐条“10 后再 30”。

cpu_kv_cache_gib 默认 0；None 是自动启动预算，正数为固定 GiB，至少 1GiB 且受 RAM/cgroup/可用内存/shm/host reserve 约束。ZDR 需要确认 shm 是 tmpfs/ramfs。默认没有开启磁盘层。不要为达成目标擅自覆盖用户明确的 0。

### 建议的下一步实现设计（仍需核查、编码与验证）

1. 建立有界内存 session registry，保存服务器不透明会话键、活动请求引用、命中/完成时间、GPU/CPU 阶段、块/副本归属；不保存明文/用户标识/内容哈希到磁盘。并发同会话、n>1、Responses/Anthropic 规范化路径一起处理。
2. 在实际本地 prefix 命中或 native CPU load 成功分配后更新计时，不把收到 HTTP/查询 cache 的尝试当成功命中。活跃请求期间不因 idle TTL 过期删除状态；以真实 engine 结束/复制完成为准，不能以网关断连就认定设备任务已经结束。
3. GPU 空闲 600s 后选择性去除该会话的安全 prefix hash，CPU 副本再可用 1800s；实际命中回载后重新开始 GPU 阶段。压力提前降级/回收时明确 CPU 计时从何时开始；不要混用“最后访问+40min”和“实际迁移后30min”两种不同合同。
4. 允许复用原生提前复制的 CPU 副本，在文档明确“600s 是 GPU 驻留策略，不是首次复制时刻”。当 CPU 池显式关闭时，仅 GPU 过期，不能承诺 RAM 30min。是否改变默认池策略需依据真实容量，不能静默扩大内存分配。
5. 块归属必须带实际 hash/alias 或 generation 验证，防止 block ID 复用误删别的请求。保护所有活动引用、native store/load pin 与 fence；针对共享前缀、partial tail、多个 cache groups/MTP 状态单独验证。
6. CPU TTL 删除必须通过协调 policy、evictable/free-list、generation、event 的 manager 方法实现，维护与原生 load/store 相同锁域。禁止直接修改 CUDA allocator 指针。
7. 空闲期也应有真正的 engine 侧 sweep。若采用私有 utility，要固定允许的方法、版本/文件哈希、身份和参数；不得开启整个 VLLM_SERVER_DEV_MODE 或公开任意 collective RPC。API 定时线程只提交受控请求，不直接操作 scheduler。若存在多个 DP engine，须确认覆盖所有拥有该会话状态的引擎；不能只扫客户端默认 core 就宣称全服务到期。
8. GPU/CPU 预分配池的容量不会因删除 hash 或把 chunk 放回 free list 自动减少。资源紧张时先缩准入与回收可重算缓存；不能把固定池逻辑空闲伪称可用 VRAM/RSS 已归还。需要缩池时应走已验证的重建/重新加载流程。
9. 原生 GPU KV 池的业务占用超过高水位（例如 90%）、实际显存余量不足或 RAM reserve 不足时，按高低水位和冷却回收最旧安全缓存；native pool 使用率与 nvidia-smi 预分配显存分开，不能因 Ultra 启动预分配约 92% 就不断清空缓存。不要每轮全局清空热前缀。清理失败维持安全状态并报告，不吞 CUDA 错误继续复用污染实例。
10. 明确开关和关闭后的成熟原生回退。预检缺接口/版本未知时在权重分配前拒绝候选或回退；不能已开始运行后拿不匹配布局继续执行。没有充分证据的 GPU/异步行为保持实验状态。
11. 用可控 monotonic 时钟验证命中重置、临界时刻、到期、活跃请求、并发同会话、压力、块重用、复制失败、ZDR、取消、重启/盐变化、配置关闭与 legacy 基线；尽量运行真实原生 manager/block pool 的 CPU 方法。mock 与 AST 提取必须明确标记。
12. 真实 GPU 验证 D2H→H2D 数值等价、混合状态/MTP、显存余量、热命中收益及长时稳定性。不能用一个网关时间戳或 TTL 状态机测试就交付“物理迁移已通过”。

## 7. 尚未完成但有意义的工作：按优先级

| 优先级 | 工作 | 当前可做 | 完成证据/依赖 |
|---|---|---|---|
| P0 | 精确逐会话 KV 闭环 | 原生接口 adapter、时钟/引用/回收、审计、CPU 集成 | 上述设计与真实安全生命周期；GPU 搬运另验 |
| P0 | 最终模型接入 | 确认 config/量化/MTP/template/processor、仓库与 Revision | 用户真实产物；不自动补未知地址 |
| P0 | 4090 48GB 实机混合负载 | A/B/C、32 主档/48 扩展、冷热缓存、取消、长队列、恢复 | 真实设备/原始 bench 与环境；不是固定 32 路 264K 容量承诺 |
| P1 | 有证据的上游 bug 审查 | 实际热路径、可复现最小输入、固定 hash、撤销与回归 | 每项结论独立证据；不承诺“一次修完所有包” |
| P1 | MTP 配对实验/收益建议 | 保留深度1原生 AV；核对接受率/verify成本/批次上下文 | 相同配置/数据/冷热状态；保持拒绝采样质量；未知热调接口不造假 |
| P1 | 实际 systemd/机器启动恢复 | 检查 linger、双单元、正常停止、崩溃、SSH断连/升级被杀 | 目标用户 manager 和真实进程；当前 mock 不替代开机 |
| P2 | 更长时间故障测试 | 用已有工具运行小时级并监测资源/队列/预约 | 至少区分合成CPU与CUDA生产负载；不空等额度 |
| P2 | 跨实例累计统计 | 设计无内容、幂等、轮换、epoch 与重启计数口径 | 不能重复相加、丢失/重放或把 counter reset 当负吞吐 |
| P2 | GPU Time/更真实硬件统计 | 先定义归属与测量方式，再考虑 profiler/NVML | nvidia-smi 整机利用率不是模型 GPU Time；不能用墙钟冒充 |
| P2 | 推荐模型一键入口 | 配置/下载框架已具备，等真实 Repo/Revision | INT4/FP4 显式对应；不得在还未知时写死占位仓库 |
| P2 | 真正内核级 Ultra 调度 | 依据实机 profiler 找瓶颈后最小可撤销改动 | 当前是网关与启动候选；不能靠模式名字声称 kernel 优化 |

先完成 KV 正确性闭环与可恢复交付，再根据实际 profiler 投入 kernel。用户强调创新应有实际价值，不能把已有 LRU/429/CPU 优化重新命名充当新增功能。

## 8. 用户性能报告的使用方法

完整排版和核查见 docs/performance/user-mtp-report-2026-11-13.md。

值得作为后续验收基线的观察：
- c8 输出吞吐 ON/OFF 360.82/301.43 ≈ +19.7%；c32 634.99/608.85 ≈ +4.3%。没有同一配置的 Oryn 版对照，不能宣称本项目固定 +30%。
- 13K 前缀冷/热 TTFT 4.677s/0.210s、命中 97.4%，支持优先做好 prefix 复用。
- 16K 长文 c32 TTFT P99 186.7s；48K×32 容量不足，要按 token 和状态成本控制在途，不只放大请求数。
- ON/OFF 同时改变 prefix caching、max-num-seqs、KV 池，±2–3% 混杂界尚未建立；TTFT 变化不能全部归 MTP。
- c36/c40 的输出吞吐实际低于 c32；平均接受长度 1.93 与单步 74.8% 的分母定义需原始 metrics 澄清。
- 2100 tok/s 是简化带宽线性外推，不是可达到上限，不代表约70%的现成优化余量。
- 模型名、vLLM 0.33.0、torch 2.14 与 CUDA 13.0 是用户报告环境，不自动等于项目固定归档/当前执行环境。

取得原始文件后保留其哈希与上下文，不强行把用户报告变成我们已完成的模型质量或 264K 验收。

## 9. 从 Git 在新环境恢复

GitHub 权限已连接时直接 clone 私有仓库；不把 token 写入 URL、命令行输出或文档：

~~~bash
git clone https://github.com/zerobudian/oryn-ai-cli.git
cd oryn-ai-cli
git status --short --branch
git log -5 --oneline
git remote -v
git worktree list
~~~

只有 bundle 时，用配套回执给的实际文件名与 SHA256；不要把示例名当已存在文件：

~~~bash
sha256sum -c SHA256SUMS.txt
git bundle verify FULL_HISTORY.bundle
git clone FULL_HISTORY.bundle oryn-ai-cli
cd oryn-ai-cli
git switch main
git fsck --full --strict
git log -5 --oneline
~~~

--all bundle 保存所有可达 refs；clone 默认不一定建立每个本地分支，原始 bundle 保留其他 refs。可用 git bundle list-heads 检查；需恢复归档 ref 时按列出的精确 ref fetch，不能误合并到 main。

代码、源码归档和历史包含在交付中。目标模型、CUDA/vLLM 安装、已有保留 venv、服务器私有配置/API key 不在源码包里。不要以“拿到 bundle”声称同时恢复了完整二进制环境或模型。

在已有主机继续时，不 reset/clean 原 worktree；先确认目录、修改和运行进程。本文列出的 /workspace 路径只是交接时的现场，不保证新机器存在。

## 10. 可复制的测试与源码恢复路线

Oryn 自有仓库建议 Python 3.12 虚拟环境。使用环境内 Python/pip，先确认 optional 依赖、磁盘和网络。下面命令需要实际安装依赖，不能只抄入报告就算通过：

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install '.[audit,conversion]'
.venv/bin/python tools/run_tests.py --summary /tmp/oryn-tests-summary.json
~~~

固定上游先校验再解包，不开启远端模型代码：

~~~bash
.venv/bin/python - <<'PY'
import hashlib,json,pathlib,tarfile
root=pathlib.Path('.')
spec=json.loads((root/'upstream/SOURCES.json').read_text())['sources'][0]
archive=root/'upstream'/spec['archive']
assert hashlib.sha256(archive.read_bytes()).hexdigest()==spec['sha256']
with tarfile.open(archive) as stream:
    stream.extractall('/tmp/oryn-upstream',filter='data')
print('/tmp/oryn-upstream/vllm-ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77')
PY
.venv/bin/python tools/audit.py --output /tmp/oryn-audit --upstream /tmp/oryn-upstream/vllm-ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77
.venv/bin/python tools/validate_lifecycle.py --cycles 50 --duration-seconds 600 --output /tmp/lifecycle.json
.venv/bin/python tools/validate_service_soak.py --duration-seconds 600 --fault-interval-seconds 20 --output /tmp/processes.json
~~~

修改解包 vLLM 前读该目录 AGENTS.md 与适用的更深指令。不要在上游目录使用 bare pip/system python 违反其规范。项目本轮没有向 vllm-project/vllm 提交官方 PR，不要绕过其人工审核/贡献政策。

真实 MLX tiny CPU 检查：
- 文本：tools/validate_mlx_cpu.py，mlx[cpu] 0.32.4、mlx-lm 0.32.2。
- 图像：tools/validate_vlm_cpu.py，另需 mlx-vlm 0.7.12、项目相容的 Transformers/Pillow。
- 两个隔离环境的精确安装命令看 .github/workflows/cpu-audit.yml，避免为方便把互相冲突的运行库混装。
- 这是随机小模型真实 CPU forward，不是实际 Oryn 或 Apple Metal 验收。

构建/安装：
~~~bash
.venv/bin/python -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
.venv/bin/python -c "import setuptools.build_meta as b; b.build_sdist('dist')"
~~~
用 checkout 外的隔离安装环境运行 tools/validate_installed.py；工具要求当前版本 wheel+sdist，并比较源码/许可/CLI。详细参数先 --help。Python wheel 构建不等于 CUDA 编译。

服务部署：
~~~bash
oryn serve /absolute/path/to/model --config /absolute/path/oryn.json --mode ultra --max-num-seqs 32
oryn --config /absolute/path/oryn.json service-plan
oryn --config /absolute/path/oryn.json service-install --start
~~~
真实模型与必要 vLLM/CUDA 先准备；自带模型可选择 --no-system-prompt。先人工确认一次加载和生成。默认 monitor 无浏览器 key；API 使用现有私有凭据。新安装不覆盖已有单元；linger、模型与 venv 需要部署机器确认。

受控升级用 release-stage / release-activate / release-rollback，按 docs/releases-and-monitoring.md。先 --help 核对精确位置参数。不能用删除旧 venv 来“节省空间”后仍承诺回退。

## 11. 补丁状态与回退

完整原始 vLLM 归档未修改；项目保留四个独立 manifest：
- mtp-sm120：置信度 D2H 非阻塞实验，默认关闭，不能未经目标 GPU 排序/数值验证开启。
- av-cpu-costs：单步 CPU 成本选择省略；运行时由 av_cpu.py 决定是否在精确原始/已补丁哈希与 all-SM120 条件下启用。manifest 的 default_enabled=false 不等于运行时一定关闭。
- awq-sm89-chunked：SM89 加载期分块重排实验，默认关闭，需 GPU 位级/显存/稳定性验收。
- awq-moe-channel：AWQ MoE group_size=-1 的负维度候选，CPU 复现/候选补丁，不代表真实 GPU 层已通过；与另一个 auto_awq.py 补丁不可盲目叠加。

~~~bash
.venv/bin/python tools/apply_upstream_patches.py --source /path/to/unpacked/vllm --patch mtp-sm120
.venv/bin/python tools/apply_upstream_patches.py --source /path/to/unpacked/vllm --patch mtp-sm120 --revert
~~~

不带 --apply 是检查。未知文件哈希拒绝覆盖；显式关闭 CPU 成本优化保留原生路径。权重/缓存已经重排或 CUDA 出错后，不得吞错并切换到不匹配 kernel；需要停止旧实例、清理资源并按可验证流程重载。流式已经输出后不自动重放。

## 12. CI、交付与备份

CI 三作业：
1. audit：CPU 测试、Ruff/Bandit、原始归档/固定上游合同、CPU 数学/缓存 handler、故障回放、wheel/sdist、checkout 外安装、源码 ZIP/bundle 恢复。
2. mlx-cpu：实际随机 tiny 文本 CPU。
3. vlm-cpu：实际随机 tiny 图像 encoder/decoder CPU。

必须确认目标 PR head 的 CI，再按用户授权合并，随后确认精确 main merge SHA 的 CI；不能用旧版本全绿代替新提交。

Git CLI 的 gh pr edit 曾因 Projects classic 废弃 GraphQL 字段失败；这不是代码 CI 失败。可用 gh api PATCH repos/zerobudian/oryn-ai-cli/pulls/NUMBER 的结构化 JSON body 更新，或使用连接器。多行 body 用文件，不把用户文本插入 shell。

tools/delivery.py：
- package 创建新输出目录，拒绝替换，要求已提交跟踪修改和完整 Git 历史。
- verify 参数是 --zip-sha256、--bundle-sha256（不是 --archive-sha256）；校验 ZIP/清单/原始归档并从 bundle 恢复比较实际 Git 树与期望 SHA。
- 配套源码包是同一 main 提交，bundle --all 保留历史和所有可达分支。新日期/commit 使用唯一输出目录和云端名称，禁止覆盖 0.8.0 原交付。

既定 Google Drive 目录：
https://drive.google.com/drive/folders/1-MK-QV2rNLauWVWImIHJ1iT6Pna-jhMb
目录 ID：1-MK-QV2rNLauWVWImIHJ1iT6Pna-jhMb

0.8.0 备份：
- 源码 ZIP：1paUzbipISLzMnq5t51IsQlM2y2ftVGr_
- 完整历史 bundle：10dlHtuQMBxAKHpGYrg-s2QEl1wmER3Fw
- 交付回执：1-LBV_YBw9CxLxZsN3_-jTa9GE3-pHyGN
- SHA 清单：1rLb2NlKBwNLrnA3KKdjy8QwCsdAhlYQH
- 独立监控故障截图：dark 1ws2svm5rgb2pJF6jwIqvdj8kPp1Rirt_；light 1CLqSs48MzCWWRQZLe62k3UvUK1me5BiX。

上述仅是已观察文件 ID，先通过连接器 metadata 读取/核对，不自行拼接未知分享 URL。0.8.0 云端校验是 name/size/parent，**未下载云端字节重算 SHA**；本地 SHA 与完整恢复已通过。历史 0.6.1 曾做过云端字节验证，不得沿用到 0.8.0 或本次新包。

上传中断先查询同目录精确文件名，避免重复。读取元数据确认实际文件 ID/大小/目录；需要云端字节校验则用连接器返回的文件引用下载再哈希，不能把“上传成功”或 Google MD5 等同于已做 SHA256。

## 13. 当前现场、依赖与真正阻塞

本轮现场 /workspace/budian-ai；CPU 审计环境 /workspace/oryn-redesign-testenv/bin/python；Apple CPU 隔离环境曾位于 /workspace/oryn-mlx-cpu 与 /workspace/oryn-vlm-cpu；新环境可能均不存在，按 CI 重建。

0.8.0 交付物现场 /workspace/oryn-080-delivery，原始执行结果 /workspace/oryn-080-evidence。本次交接附件位于 /workspace/oryn-handoff-20261121；这些本地路径不能代替用户实际拿到的 bundle/交接文件和云端备份。

真正缺少的是实际模型/权重与目标 NVIDIA/Apple 设备、可用 nvcc/Metal 和真实用户 systemd 管理器。已经获得用户性能表，但没有原始 bench/metrics。当前没有新的 KV 实现可交付，不要把调研截图、全局代次或测试替身说成 GPU 迁移已跑通。

## 14. 给下一位 Agent 的开始指令

先确认最新 main、分支、工作区与交付回执；检查是否有人已推进本文件后的 KV 工作。不要重复归档、恢复 OpenJEV、重新改 UI 或从旧分支拉回代码。读取当前测试与 native 源码后，先提交可审查的 KV 具体设计和失败用例，再实现会话—块归属/时钟/引用保护/安全 sweep，做 CPU 与端到端合同，审计全部终止与错误路径，保留开关/回退。缺 GPU 的结果单独标为未验收。按用户授权完成适用检查、PR、main CI、本地完整历史和云端交付，再更新交接。

用户希望得到能继续工作的代码与证据，不希望收到“提醒你自己操作”、反复常规许可、没有实现的“已优化”，或为了完整措辞而捏造所有上游已经修完。

## 15. 2026-11-21 后续进展（OpenCode 接手）

核对：main 仍为 `7a37a8d3869b126d26db4bf4a919022ace2d7688`，PR #20 已合并，CI 44909044352 之外的精确提交 CI `44893501835` 三作业成功；无开放 PR、无 stash。仓库重新克隆于 `~/ZCodeProject/oryn-ai-cli`，未沿用旧的 0.3.10 导出快照。

本轮交付（PR #21，分支 `feat/session-kv-policy`）：

- `docs/session-kv-lifecycle.md`：逐会话 KV 合同、固定上游接口映射、状态机、安全规则、多 DP、指标、测试计划与分阶段实施。
- `budian/session_kv.py`：有界 `SessionKVRegistry`。只产出回收计划，不触碰上游；GPU 块 ID 与 CPU offload key 分属两套命名空间；claim 带代次；活跃请求与 load pin 不产生计划；失败保持到期；过期记录在 sweep 时清理。
- `budian/session_kv_runtime.py`：`SessionRequestTracker`（req_id → HMAC 会话摘要，原值不保存）与 `SessionEvictionExecutor`（调用前复核活跃块、可选锁、批量上限、失败保持）。
- 新增 40 项 CPU 测试（`tests/test_session_kv.py` 23 项、`tests/test_session_kv_runtime.py` 17 项），Ruff `F,E9` 通过。

**未完成，且不得声称完成**：

1. P0.3 connector 适配器与引擎安全点接入（`on_schedule_end` 或私有 utility）尚未实现。执行器目前没有生产调用点。
2. 真实上游 CPU manager / block pool 联测未做，因为本机无法安装 vLLM（Intel Mac，项目要求 torch>=2.6）。
3. P0.4 GPU 验收（D2H/H2D 数值等价、混合 SWA/MTP、热命中收益、长时稳定性）仍阻塞于无 GPU/权重。
4. 没有暴露配置开关：未接线时开启按时间触发的 sweep 会在缺少引擎命中信号时误回收活跃会话。

下一步：在具备 vLLM 的 Linux/GPU 环境中读取 `kv_offload/offloading/scheduler.py` 的作业构造与 finished 回调，把 `SessionRequestTracker` 的 `start/hit/finish/pin/unpin` 对应到 connector 回调，把 `SessionEvictionExecutor.sweep` 放进 scheduler 串行安全点；随后再做真实 CPU manager 联测与 GPU 验收。

后续补丁（同一天，PR #22）：新增 `SessionKVRegistry.touch` / `SessionRequestTracker.touch` 的增量合并语义（connector 按 key lookup，不能整体替换既有归属）；设计文档第 13 节记录了固定上游的源码结论：多别名块可直接按块 ID 失效、CPU 层无公开单 key 移除接口、partial tail 与分组由上游 scheduler 负责。

硬化补丁（PR #23）：同一 req_id + 同一会话的 `start` 改为幂等；不可重试的回收失败把记录标为 `blocked`（不再无限重试，需整代重建恢复）；新增 20×400 步随机操作序列的不变量测试与同种子重放测试。

组合层补丁（PR #24）：`budian/session_kv_manager.py` 提供 `SessionAwareManager`，对原生 `OffloadingManager` 做纯委托并把回调映射到 tracker/executor；会话值从 `kv_transfer_params['_oryn_session']` 读取后立即哈希。仍未注册 out-of-tree spec，也没有真实 engine/GPU 证据。

热路径补丁（PR #25）：lookup 改为 O(1) `note_activity` + 每请求 key 缓冲、每步一次合并；`expire` 增加最小 deadline 快速路径；`hit` 改为合并而非替换；基准 8192 key 从约 40 秒降到 158 ms。另确认网关 `ENGINE_FIELDS` 已拒绝客户端提交 `kv_transfer_params`，无需新增剥离代码。

端到端合同补丁（PR #26）：`tests/test_session_kv_engine.py` 用假引擎按真实回调顺序驱动，覆盖 600/1800 边界、活跃阻止、命中重置、并发同会话、瞬时失败重试、永久失败阻塞与 rotate 恢复。仍为纯 CPU、无 vLLM 依赖。

开关补丁（PR #27）：`SessionAwareManager(mode='off'|'observe'|'enforce')`，默认 `enforce`；`observe` 只计数计划不执行，`off` 纯委托、零簿记。

有界性补丁（PR #28）：`request_max_age_seconds` 可选释放超龄请求（先 flush 再 finish）；blocked 记录不计入注册表上限；永久失败后重算最小 deadline。

性能补丁（PR #29）：`offload_keys` 内部改为有序 dict，计划时物化 tuple；`BlockClaim` 去掉未使用的 aliases 并启用 slots；`note_activity` 不再更新 deadline 缓存；key 缓冲上限 `key_buffer_limit`（默认 32768）。16k key / 1000 批 flush 从约 1000 ms 降到 7.7 ms。

清理补丁（PR #30）：`blocked_records` 改为实时值并新增 `blocked_total`；`forget()` 同步阻塞/过期计数；observe 使用 `plan_only` 不迁移 phase；isolated lookup 不缓冲；`__getattr__` 缺失 native 时抛 `AttributeError`。

接入补丁（PR #31）：新增 `session_kv_mode`（off/observe/enforce）与 `budian/session_kv_spec.py`（失败回退原生）；`host_kv.plan` 按模式选择 spec；网关在 normalize 后注入 `_oryn_session`；工厂 `build_session_manager` 负责参数校验与 enforce 前置条件。尚无 GPU block 桥接与 CPU 逐 key 回收，enforce 会在工厂处回退。

实机验收（PR #32）：Ada 32GB + Qwen3.8-27B-INT4 跑通 `oryn serve`；spec 在真实 vLLM 中加载；D2H 6.71GB、H2D 322MB；VLM 成功。报告见 `docs/gpu-acceptance-2026-11-22.md`。

修复补丁（PR #33）：hybrid/GDN 模型在自动 MTP 计划中强制固定深度（关闭 adaptive verification）；supervisor 保留有界、脱敏的 backend 错误尾部并写入 `backend-error.log`。

运维缺口补丁（PR #34）：CPU KV 预算把 cgroup `inactive_file`/`total_inactive_file` 计为可回收；preflight 报告 flashinfer+ninja 缺失；显式 MTP 覆盖对 hybrid 同样强制 fixed；错误尾部覆盖 OOM/段错误并暴露日志路径；observe 模式限频记录计划计数。MTP 草稿/接受率本已由 `admission.observe_mtp` 经 `/v1/oryn/status` 的 `mtp` 字段提供，未重复实现。


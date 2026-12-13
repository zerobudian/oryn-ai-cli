# 可选 vLLM 上游执行补丁

固定原始来源：vllm-project/vllm `e6cb0014d5d6295c3cd09dc73208b024e8937d7e`，Apache-2.0；锁定归档 `upstream/archives/vllm-upstream.tar.gz` 为 56,594,755 字节，SHA-256 `c4f2c204dec81f771da72f34fd710b9da500f787f180b5f43f8f8977e75c62c1`（见 `docs/upstream-lock.json`）。旧快照可从 Git 历史恢复。原始完整归档保持不变；补丁与有哈希门禁的 CPU 方法适配单独保存，没有发布到 vLLM 官方仓库。AV 两项补丁所修改的原始函数经 AST 对比未改变，仍未完成 GPU 验证。

## 会话 KV 调度事件候选

`session-kv-ownership-events` 默认不应用，在固定调度器的运行请求分配、等待请求的 `started`/prefix 命中/分配、抢占释放前、请求结束释放前和 prefix reset 后，向支持该接口的 connector 发送只读观察事件。`started` 对无会话身份的匿名请求同样生效，匿名块只计为共享者；`finished` 释放活跃引用但保留归属；reset 会丢弃旧观察并重建新的 incomplete 索引。无此接口时保持原行为；观察失败不会中断原调度。事件不记录会话原值，connector 只在内存中保存带密钥的摘要。固定快照外的文件不能应用此补丁：

```bash
python tools/apply_upstream_patches.py --patch session-kv-ownership-events --source /path/to/vllm
python tools/apply_upstream_patches.py --patch session-kv-ownership-events --source /path/to/vllm --apply
python tools/apply_upstream_patches.py --patch session-kv-ownership-events --source /path/to/vllm --revert
```

该桥仍不能证明独占归属：块复用要依赖另一个 `session-kv-pool-events` 补丁的池事件，未应用池事件时同一块的新别名会使索引保持 incomplete；调度补丁本身也不会把索引升级为完整。它不会启用 enforce 或执行回收。CPU 测试运行从固定源码提取的方法和补丁往返，不能代替真实 GPU／多进程验收。可读 diff：[session-kv-ownership-events.patch](session-kv-ownership-events.patch)。

`session-kv-pool-events` 是另一个默认不应用的实验补丁，作用于固定版本的 GPU BlockPool：通知 free 块重新分配、哈希别名插入或移除、成功 reset。观察 connector 在 `bind_kv_cache_manager` 仅向 GPU 池注册回调；不存在回调时保留原生行为，回调失败不影响调度。观察状态始终 incomplete，也不会启用回收。与调度事件补丁分别修改不同源码文件，可独立应用和撤销：

```bash
python tools/apply_upstream_patches.py --patch session-kv-pool-events --source /path/to/vllm
python tools/apply_upstream_patches.py --patch session-kv-pool-events --source /path/to/vllm --apply
python tools/apply_upstream_patches.py --patch session-kv-pool-events --source /path/to/vllm --revert
```

CPU 测试组合了固定源码的 pool 方法、观察 connector 和替身块；未在 GPU、多进程或真实 Qwen4 上验证。源码门禁只接受原版或该补丁后的精确 SHA-256。[可读 diff](session-kv-pool-events.patch)。

## 会话 KV 空闲唤醒候选

`session-kv-idle-wakeup` 是默认不应用的实验补丁，仅给固定 vLLM 的引擎输入队列增加可选超时。只有 connector 同时提供 `oryn_idle_timeout()` 和 `oryn_on_idle_timeout()` 时才启用；前者返回到期前秒数或 `None`，后者在队列到期且引擎无请求时由引擎调度线程调用，并仅在成功处理后返回 `True`。到期值 0 至少等待 1 秒；deadline 或回调异常会记录不含敏感信息的错误，回调不返回 `True` 也视为未完成，退避 60 秒且不终止引擎。正常新请求和关闭仍能立即唤醒；reset 后由 connector 撤销或重设其 deadline。回调实现必须自行持有 native manager 锁，并重新验证 session 活动、完整归属、CPU 副本和在飞传输。

当前观察 connector 在显式 observe 模式实现了这对方法：到期只记录一次当前会话状态版本的观察结果，未修改的版本不会反复唤醒；reset 和 shutdown 后撤销 deadline。补丁本身不进行迁移或回收，不会开启 enforce，也不提供 10 分钟/30 分钟的完整保证。CPU 测试从固定归档提取实际引擎方法，与真实观察 connector 和会话管理逻辑联测，覆盖回调线程、锁、到期、重复到期的等待、新请求、reset、关闭和异常；native 基类及缓存仍是 CPU 替身，尚无实际 GPU/多进程验收。仅在独立源码树检查或试用：

```bash
python tools/apply_upstream_patches.py --patch session-kv-idle-wakeup --source /path/to/vllm
python tools/apply_upstream_patches.py --patch session-kv-idle-wakeup --source /path/to/vllm --apply
# 停止服务后撤销，并重装或重启对应引擎
python tools/apply_upstream_patches.py --patch session-kv-idle-wakeup --source /path/to/vllm --revert
```

可读 diff：[session-kv-idle-wakeup.patch](session-kv-idle-wakeup.patch)；原始/补丁哈希与精确替换见 `budian/patches/session-kv-idle-wakeup.json`。

## AWQ MoE `group_size=-1` 加载候选

固定上游的 MoE Marlin 形状检查接受 `group_size=-1`，但 `AutoAWQMoEMethod.create_weights` 直接用 `-1` 除以维度，分配负形状的 scale 张量时失败。同版本的 AutoGPTQ MoE 对此使用每个专家各一组、`CHANNEL` 加载策略。本候选对 AWQ MoE 采用相同的组数和加载策略；普通正数分组保持原有分配路径。当前目标 27B 稠密模型不依赖这个 MoE 修复。

补丁**默认不应用**，仅供明确选择对应格式的独立 vLLM 源码树试验：

```bash
python tools/apply_upstream_patches.py --patch awq-moe-channel --source /path/to/separate-vllm
python tools/apply_upstream_patches.py --patch awq-moe-channel --source /path/to/separate-vllm --apply
# 停止服务后撤销源码；重新构建/安装并重启才能恢复原上游路径
python tools/apply_upstream_patches.py --patch awq-moe-channel --source /path/to/separate-vllm --revert
```

固定原始文件哈希与改后哈希见 `budian/patches/awq-moe-channel.json`；未知文件拒绝修改。该补丁和 `awq-sm89-chunked` 修改同一个文件，工具**不支持叠加**，会拒绝另一个补丁已应用的源码；使用独立 checkout，不能强行覆盖。CPU 测试执行原始归档的真实方法，复现负维度并检查单组分配、普通组形状／加载属性和可逆性；它不验证完整 checkpoint 的 loader、权重数值、CUDA kernel 或推理质量，不能视为生产可用或性能收益。真实 AWQ MoE 权重和对应 GPU 验收前不应启用。

## 0003：实验性 Ada AWQ 分块重排

固定上游的 AWQ 线性权重加载在 `auto_awq.py` 一次解包整层、调整顺序并重新打包。新候选按最多 2048 个输入行分块生成相同的 INT32 打包输出，减少单次临时张量的理论上界；零点处理及后续上游 kernel 选择不变。这是**加载阶段**的候选，不是新的推理 kernel，也不意味着 decode 或吞吐加速。

补丁只针对已固定的原始源码哈希；应用它本身需要显式操作。应用后还要在服务启动前显式设置 `ORYN_AWQ_CHUNKED_REPACK=1`，且实际权重在 CUDA 设备、计算能力为 SM89、bits=4 时才进入候选；其他条件走未改动的上游分支。全局 `BUDIAN_RTX_OPTIMIZATION=off` 优先关闭候选。未启用环境变量也可立即回退原分支，但需重启服务；若需恢复源码，停止服务后使用 `--revert` 并重新构建/安装或切回原 wheel。未知源码哈希拒绝应用。分块期间分配失败、CUDA 错误或 OOM 会向上传播，不会把部分重排的权重交给其他 kernel；应终止受影响进程并重新加载。不要在正在运行的实例上切换实现。

`preflight` 在请求实验开关时把候选补丁哈希加入证据环境，并要求单独提供已安装源码、CUDA 位级结果、加载稳定性和显存测量证据；旧基线证据不能直接覆盖实验配置。这里记录的是**请求和候选哈希**，不是实际加载或执行证明。当前无 GPU 证据，严格 `verified` 模式不会凭 CPU 测试通过该实验。

```bash
python tools/apply_upstream_patches.py --patch awq-sm89-chunked --source /path/to/separate-vllm
python tools/apply_upstream_patches.py --patch awq-sm89-chunked --source /path/to/separate-vllm --apply
# 使用匹配工具链重新构建并安装；仅在实验服务启动前显式设置：
ORYN_AWQ_CHUNKED_REPACK=1 oryn serve /path/to/real-awq-model
# 停止服务，撤销并重新构建/安装：
python tools/apply_upstream_patches.py --patch awq-sm89-chunked --source /path/to/separate-vllm --revert
```

位级 CPU 测试使用原始归档中的真实上游函数，覆盖多种形状、2048 行分块边界、INT32 符号位、关闭开关和非 CUDA 基线路径，检查哈希门禁、统一 diff 与原样撤销。一轮单线程合成 CPU 对照见 [原始数据](../../docs/audit-redesign/awq-chunked-cpu.json)：8192×128 个打包 INT32 输入的输出 SHA256 相同；进程 RSS 高水位增量约 71.8 MiB 对 30.1 MiB，耗时约 249 ms 对 77 ms。RSS 是近似采样，单次 CPU 合成实验不能外推真实 4090 的显存峰值、启动速度或任何推理性能。尚未验证 CUDA 数值、真实 AWQ 权重、TP 分片、4090 48GB 或长期稳定性；候选保持默认关闭。

## Qwen4 打包 PLE 命名兼容候选

社区转换 `zerobudian/Qwen4-35B-A3B-NVFP4` 的 PLE 表使用
`ngram_embedding.shard_<i>.weight_packed`、`shard_<i>.weight_scale` 和每 shard
`shard_<i>.weight_global_scale`。固定 vLLM 的 PLE loader 只接受
`shard_<i>.weight`、`shard_<i>.weight_scale` 和每层一个 `weight_scale_2`，
因此直接加载会在 PLE 阶段失败。

`qwen4-ple-checkpoint-compat` 是默认不应用的 NVIDIA PLE loader 补丁：把
`weight_packed` 视为 `weight`，收集全部 shard 的 `weight_global_scale`，要求
它们一致，并把倒数写入 `weight_scale_2`（compressed-tensors 存 encode scale，
PLE decode 需要乘数）。不一致、非标量或零 scale 会拒绝加载，而不是猜测。

```bash
python tools/apply_upstream_patches.py --patch qwen4-ple-checkpoint-compat --source /path/to/vllm
python tools/apply_upstream_patches.py --patch qwen4-ple-checkpoint-compat --source /path/to/vllm --apply
# 停止服务；撤销后重新构建/安装或使用原版 wheel
python tools/apply_upstream_patches.py --patch qwen4-ple-checkpoint-compat --source /path/to/vllm --revert
```

同时需要在该 checkpoint 的 `config.json` 声明 `text_config.ple_embedding_dtype:
"nvfp4"`；可用只改 JSON 的工具：

```bash
python tools/prepare_qwen4_ple_checkpoint.py --checkpoint /path/to/NVFP4
python tools/prepare_qwen4_ple_checkpoint.py --checkpoint /path/to/NVFP4 --apply
```

该补丁只针对固定 NVIDIA 源码 `e6cb0014`，CPU 测试覆盖 apply/revert、命名映射
与 reciprocal 逻辑；**没有真实权重、GPU、数值或吞吐验证**。INT4 PLE 没有对应
上游方法，不能用此补丁冒充支持。可读 diff：
[qwen4-ple-checkpoint-compat.patch](qwen4-ple-checkpoint-compat.patch)。

## 0001：SM120 MTP 置信度非阻塞 D2H

固定上游的 AdaptiveVerificationManager.record_confidences 每步等待另一份双缓冲 D2H event 完成，随后切换供 CPU 预算估计读取的缓冲。补丁增加显式开关：当 event 未完成时，刷新当前 GPU 置信度，但保持已完成的 CPU 估计、待重置列表和缓冲索引，不等待、不覆盖 in-flight staging buffer，也不再排入一份 D2H。event 完成后照常处理请求重置、换槽和复制。

该数据用于预算估计；目标模型 sampler/rejection verifier、预算分配和费用数学没有改动。但不同预算与调度可能影响执行轨迹，因此仍需质量和 CUDA 顺序验收，不能凭代码比较承诺数值/质量或速度。

只有显式 `ORYN_MTP_NONBLOCKING_D2H=1` 且当前 GPU capability==(12,0) 才进入新路径，默认仍阻塞。Oryn 服务还要求全体选中 GPU 都为 SM120、已开启 adaptive MTP、安装文件匹配补丁后的精确 SHA256。没有实际 GPU 测试，故配置 `mtp_nonblocking_confidence_copy` 默认 false。其他架构和关闭开关时继续原路径。

## 应用、编译、撤销

```bash
# 对独立解包目录检查；默认不修改
python tools/apply_upstream_patches.py --source /path/to/unpacked-vllm
python tools/apply_upstream_patches.py --source /path/to/unpacked-vllm --apply

# 在具备匹配工具链的 Linux GPU 设备上构建、安装（本轮未编译 CUDA）
python tools/vllm_build.py --source /path/to/unpacked-vllm \
  --target cuda --cuda-arch-list 12.0 --cuda-version-ceiling 13.0 --execute
# 安装构建出的 vLLM wheel 后，以实际模型配置显式开启
oryn config set mtp_nonblocking_confidence_copy true
oryn preflight

# 先停服务并关闭实验开关；撤销源码后重新构建/安装或使用原版 wheel
oryn stop
oryn config set mtp_nonblocking_confidence_copy false
python tools/apply_upstream_patches.py --source /path/to/unpacked-vllm --revert
```

不传架构列表继续保留上游构建目标；示例 12.0 只表示当前单卡构建选择，不删除其他架构源码。工具先验证原始/补丁后文件哈希，拒绝未知修改；应用与撤销幂等，原子替换单个文件。正在运行的 Python 已加载代码不会随源文件撤销而热更新，必须停止并重启。

可读 diff：[0001](0001-sm120-mtp-nonblocking-confidence-copy.patch)。机器可读前后哈希和上下文：budian/patches/mtp-sm120.json。CPU 状态机回归检查未完成 event 无等待、GPU 置信度更新、请求 reset 不丢失、槽位不提前切换，以及关闭开关与原函数行为一致；这不证明实际 CUDA stream/event 顺序、硬件收益或真实模型表现。

## 0002：单步 MTP 的 CPU 工作量优化

固定上游 `AdaptiveVerificationManager.get_num_tokens` 每步对置信度做 FP64 累乘。只有一步时，累乘就是该步的 FP64 值，可以省去这次 NumPy 操作；末尾的非草稿 token 总量也已经算过，不必再次遍历字典求和。多步保留原累乘，所有 dtype、置信度排序、费用表、预算选择与返回值不改。实际固定源码与适配方法的 120 组 CPU 数值/批次预算对照、单步逐值检查及 CPU 测量保存在 `docs/audit-0.6.0/`。

Oryn 默认仅在全 SM120、开启 adaptive MTP、draft 上限为 1、专项策略与 `mtp_cpu_cost_optimization=true` 时尝试绑定 CPU 方法。先核对整个上游文件 SHA256，再确认原方法未被其他适配改写；未知文件、缺少接口、其他 GPU 或多步配置回退原方法。可用 `--no-mtp-cpu-cost-optimization` 关闭并重启。适配不写安装目录、不改 CUDA kernel，选择/回退原因保存在注册配置类的 `oryn_av_cpu_policy` 属性中。

初次“省去显式 cast”候选没有一致的 CPU 收益，因此没有保留该候选。最终 CPU 小测仍有负载/批次差异；不声称所有配置都最快，更不能外推 Decode、MTP 或 GPU 吞吐加速。CPU 分支与实验 D2H 分支是独立开关，D2H 仍默认 false。

如需审阅或在独立 SM120 源码树构建，可实际应用同一改动：

```bash
python tools/apply_upstream_patches.py --patch av-cpu-costs --source /path/to/separate-vllm
python tools/apply_upstream_patches.py --patch av-cpu-costs --source /path/to/separate-vllm --apply
# 停止服务；撤销后重新构建/安装或改回原版 wheel
python tools/apply_upstream_patches.py --patch av-cpu-costs --source /path/to/separate-vllm --revert
```

可读 diff：[CPU 成本选择](av-cpu-costs.patch)；机器清单 `budian/patches/av-cpu-costs.json`。两个文件补丁碰到同一源文件，工具不会把未知组合强行叠加；用不同 checkout，或在显式采用 0001 的精确源文件上使用已兼容该哈希的 CPU 运行时适配。手工应用 0002 后，关闭运行时开关不能撤销磁盘源码，必须显式 revert 并重启/重装。源码补丁为单目标构建提供，不自动改写其他显卡的安装。

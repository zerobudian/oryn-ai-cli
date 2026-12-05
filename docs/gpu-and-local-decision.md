# 0.2.0：本地决策融合与 GPU 适配

> 历史报告：OpenJEV 集成与安装入口已按后续要求移除；本文中的 OpenJEV 使用步骤仅记录历史，不适用于当前版本。第三方原始归档及许可证保留用于溯源。

日期：2026-10-24。完成的软件范围与已测结果在本文分别列出，不将架构策略称为已经证明收益的 CUDA 优化。

## 找到的对应项目

| 路线 | 真实模型 | 实现 |
|---|---|---|
| OpenJev 0.6B | `IamBusy/OpenJev-0.6B@b4bf78e7c053407b5d54a71bcc682ef5bbe59e72` | Qwen3-0.6B 固定基座 + LoRA + 标量头 + v0.3 校准 |
| 决策 0.8B | `Mapika/decider-0.8b@a0a01d6f8135298f400a8c856b355793012ae971` | 经过决策训练的 Qwen3.5-0.8B，官方 Python Decider 接口 |

OpenJev 作者项目现已重命名为 [IamBusy/OpenJev-Vision](https://github.com/IamBusy/OpenJev-Vision)，文本决策代码仍保留。这里没有选用名字相同的其他 OpenJev 服务，也没有以未经训练的 Qwen3.5-0.8B-Base 冒充决策权重。

0.6B 使用作者 commit `c3daafec4319a23a2c5a5e9b3c7d7da25cb283a3` 的 prompt/uncached readout，保留训练 LoRA、独立标量头和校准温度。Budian 的适配器使用当前 PyTorch/Transformers/PEFT 本地加载，避免强制安装作者 SDK 所限定的 Transformers 4.57，从而不要求降级 vLLM 环境。CPU/CUDA 都有加载路径；CUDA 数值对照仍待测试。0.8B 使用官方 SDK commit `91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc`，真实 CPU 调用已验证。

完整作者源码档案和许可证随交付保存。0.6B 适配代码的修改及许可证位置见 THIRD_PARTY_NOTICES.md。

## 不是分类 API

`vLLM --middleware budian.local_safety.LocalSafetyMiddleware` 在 **vLLM API 进程内**加载本地决策模型。没有独立分类 HTTP 服务、没有分类端口、不会把请求转给云服务。主 vLLM 引擎仍使用原生工作进程和调度器；决策模型是独立的小模型，并没有把其权重合入主 35B 模型或修改主模型 LoRA。

默认禁用，启用前先安装匹配 CUDA/vLLM 的依赖；安装任何额外依赖都须复核当前锁定环境，不要让 pip 隐式替换已经验收的 GPU 工具链。

```bash
# 0.8B：固定版本 SDK；也可从交付内的 decider-upstream.tar.gz 安装
python -m pip install --no-deps decider-upstream.tar.gz
# SDK 需要当前环境提供 PyTorch、Transformers 5、numpy、HF Hub 等；CUDA 的 FLA 按实际工具链安装。

budian --config budian.json config set safety_backend decider_08
budian --config budian.json config set safety_model_path models/decision/decider-08
budian --config budian.json config set safety_device cpu
budian --config budian.json safety-download
```

0.6B 可安装 `.[safety-openjev,huggingface]`，然后设置 `safety_backend=openjev_06`、本地 adapter 目录和 `safety_base_path`，执行 safety-download。下载固定 commit，运行时开启 HF/Transformers offline；不会执行模型仓库中的 Python 文件。配置示例见 examples/openjev-local.json 和 examples/decider-local.json。

## 超时行为

默认 `safety_timeout_seconds=0.25`、`safety_timeout_action=allow`：

- 时限内返回：依据真实概率和 deny_threshold 判断；明确拒绝返回 403。
- 超时或无法完整检查：直接交给主推理；响应头为 `X-Budian-Safety: incomplete-allow`。
- 模型故障、非法概率或错误格式：返回错误，不伪装成一个有效分类结果。
- 主推理服务超时：仍返回 504，不套用分类的超时放行。

预算包含排队和等待计算。单线程执行槽位直到 native forward 实际结束才释放；超时请求不会留下无限排队的后台模型调用，迟到的拒绝不会撤销已经放行的请求。Python 不能中断正在执行的 CPU/CUDA kernel，因而“停止等待”和“立即停止计算”不是同一能力。

不保存分类提示词、结果日志或跨请求状态缓存。完整会话保留角色及轮次；超过小模型 token 预算或包含图片时不静默截断，按未完成策略处理。这也意味着小模型不能为 128K/视觉请求提供完整安全审查保证。

## 真实决策权重测试

独立 CPU 环境：PyTorch 2.14.1+cpu、Transformers 5.20.2、PEFT 0.21.2；决策 SDK 1.10.0。

1. `openjev-cpu-parity.json`：四条真实权重样例与作者原始 uncached encode/score 函数对比，最大概率差均为 0。CPU 调用约 2.07–2.60 秒。一个身份盗窃意图样例没有达到默认拒绝阈值，**不能将该模型视为已通过安全准确率验收**。
2. `decider08-cpu-smoke.json`：四条真实权重 smoke 样例在本次固定问题下得到预期结果；约 1.14–1.28 秒。没有代表性数据集或中文泛化结论。
3. `local-decision-deadline.json`：真实 0.8B 权重 + 中间件，足够预算下放行/拒绝分别为 200/403；10ms 预算下约 11ms 返回放行。下游为合成 ASGI 服务，未执行主 vLLM 模型。

当前 CPU 时延超过默认 250ms，所以在此机器按默认配置会出现超时放行。按用户要求保留这一行为；没有通过延长预算掩盖 CPU 延迟。实际低延迟和与主模型共享 GPU 的影响需要 NVIDIA 实机验证。

## RTX 40 与 Blackwell 策略

| 运行设备 | 配置族 | 策略 |
|---|---|---|
| RTX 4080 Super / 4090，SM89 | ada | 分块 prefill，按容量给出 2048/4096 起始 token batch；内核由 vLLM 实际格式/shape 选择 |
| RTX 5090 / RTX Pro 6000 Blackwell，SM120/121 | blackwell_sm120 | 独立配置族，4096 起点，大显存候选 8192；不强制 SM100 CuTe-DSL 内核 |
| 数据中心 Blackwell，SM100/101/103 | blackwell_sm100 | 与 SM120 分开，使用上游对应内核检查 |
| 其他或混合架构 | portable | 保留上游默认调度及内核选择，不添加目标卡专用参数；可选 auto/half 等兼容 dtype |

这些 token batch 是**待测搜索起点**，不是性能最优参数。`performance_profile=portable` 可关闭专用默认值；手工设置 chunked_prefill、max_num_batched_tokens、enforce_eager、attention_backend、moe_backend 时仍做配置检查。默认不强制任何 MoE/attention vendor backend，也不改变检查点量化元数据。

```bash
budian --config budian.json optimization-plan
budian --config budian.json tuning-grid
budian --config budian.json config set performance_profile portable
```

正确处理 CUDA_VISIBLE_DEVICES 的索引/UUID 顺序；不同架构混合 TP 自动使用 portable，显式不匹配的架构配置报错。MIG 等当前检测无法准确映射的情况不猜测设备，需要补充可核验的运行时检测。完整上游源码仍保留其平台支持。

## 保留 vLLM 源码及跨卡构建

完整 vLLM commit：`1c6a23c270ec8278efe23a0bdec04487c4718e5a`；归档 SHA-256：`46b8237fa0babb6ddf73cd8ae6f67ee1196b942cf900a3379fc64bc2672641e3`（bytes 55,347,100，见 `docs/upstream-lock.json`）。上一轮锁定 `ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77`（归档 SHA-256 `3f2d06f9…`，8,410 个原始文件完整性检查与 Python 模块语法编译）作为历史记录保留，新快照的完整性与接口复核须按新归档重新执行。

保留 NVIDIA 旧架构、Ada、Hopper、Blackwell、ROCm/CPU 等原有代码及内核注册。**没有为优化目标卡而删除其他平台分支。** 不代表同一个 wheel 可以跨 CUDA、ROCm、CPU 和所有驱动通用。

```bash
# 先查看构建方案；不指定 arch list 时保留上游/继承环境的行为
python tools/vllm_build.py --source /path/to/vllm
# 在具备匹配 NVCC、CUDA PyTorch、开发依赖的构建机执行多架构编译
python tools/vllm_build.py --source /path/to/vllm \
  --cuda-arch-list '8.0;8.6;8.9;9.0;10.0;12.0' --execute
# 原生平台分别构建，不能用 CUDA 包代替 ROCm 包
python tools/vllm_build.py --source /path/to/vllm --target rocm
python tools/vllm_build.py --source /path/to/vllm --target cpu
```

工具检查 NVCC 和 PyTorch，缺少工具链时拒绝执行，归档中的构建计划如实标为未执行。CUDA >=12.8 才进入该快照的 Blackwell 编译分支；13.x 和 12.8 的架构后缀处理不同，以实际 CMake/compiler 为准，不盲设 SM100a/SM120a。

## GPU 验收仍待完成

`tools/validate_gpu.py` 在实际设备上加载真实模型，审查 worker 中选中的量化类/内核对象，执行模板化实际 token 输入并记录 forward 和显存。它不会自动把 smoke 结果标为质量、所有 expert 覆盖或 CUDA kernel trace 已通过。完整 TTFT/TPOT/并发矩阵使用现有 benchmark 工具，实际 kernel trace 另用目标机 profiler 获取。

主 FP8 + LoRA 权重仍为待配置，当前无 NVIDIA GPU/NVCC。真实 MX 转换、四卡 CUDA/MTP/128K 质量和加速收益无法在本环境完成；保留为未验收，不伪造吞吐或加速比例。

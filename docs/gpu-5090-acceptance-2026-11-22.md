# RTX 5090（Blackwell sm_120）阶段验收报告

| 项目 | 内容 |
|---|---|
| 报告编号 | ORYN-ACC-5090-2026-11-22 |
| 报告状态 | 阶段验收报告（Stage Acceptance），非最终验收 |
| 证据等级 | 终端实测摘要；原始 JSON 未取回 |
| 适用范围 | 单卡 RTX 5090 32GB、sm_120、vLLM 0.32.0 |
| 日期 | 2026-11-22 |

> 本报告仅记录实际执行过的内容。容量测试上限为 **c18**（c32 及以上已按要求取消）。
> 本次矩阵未全部完成：实例在证据收集阶段被远端断开，原始 JSON 仍位于实例数据盘且未取回。
> 因此下列数字来自终端实测输出（`gpu_load.py` 摘要），不作事后推断，也不构成未列指标的结论。

## 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090，32607 MiB，sm_120（Blackwell） |
| 驱动 | 595.71.05（CUDA 13.0） |
| 系统 | Ubuntu 22.04.5，208 vCPU，约 754GB RAM，数据盘 50GB |
| 引擎 | vLLM 0.32.0，torch 2.13.0+cu130（CUDA 13.0），compressed_tensors 0.17.0 |
| 网关 | `oryn serve`（gateway + supervisor + worker），端口 6006 / backend 8000 |

## 模型

| 项 | 值 |
|---|---|
| 仓库 | `primitive-ai/Qwen3.8-27B-mixed-NVFP4-FP8`（ModelScope） |
| 架构 | `Qwen3_5ForConditionalGeneration`，64 层混合注意力（每 4 层 1 个 full attention），MTP 1 层，含视觉编码器 |
| 量化 | compressed-tensors：self-attn 与前 8 层 linear_attn 为 FP8 W8A8，其余 linear_attn/MLP 为 NVFP4 W4A4 |
| 权重 | 5 分片，22.2GB；分片 size 与 ModelScope 清单一致（下载中曾因双写损坏，已全部重下）。SHA256 校验脚本已就绪但实例断开前未执行完，**哈希未核对**；模型成功加载并完成推理 |

## 启动配置与实测

- `max_model_len=64000`、`gpu_memory_utilization=0.95`、`max_num_seqs=32`
- `retention=kv`、`session_kv_mode=observe`、`cpu_kv_cache_gib=8`
- vision 开启；MTP 自动计划选中 `method=mtp, num_speculative_tokens=1`（固定深度）
- 成功启动后：`phase=ready`，显存占用 **27,618 MiB**

后端实际命令确认加载了：
- `--kv-transfer-config {... "spec_name": "SessionKVOffloadingSpec", "spec_module_path": "budian.session_kv_spec", "session_kv_mode": "observe" ...}`
- `--speculative-config {"method": "mtp", "num_speculative_tokens": 1}`

## 吞吐实测（输入为字符近似，实际 token 见 `prompt_tokens`）

| 场景 | 实际 prompt | 完成 tokens | TTFT P50 | TTFT P99 | 输出 tok/s | 总 tok/s | 墙钟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K 目标，c1 | 7,343 | 69 | 2.13s | 2.13s | 28.2 | 3,029 | 2.45s |
| 8K 目标，c18 | 132,182（18×7,343） | 2,289 | 14.05s | 21.92s | 101.8 | 5,978 | 22.49s |
| 60K 目标，c1 | 53,763 | 147 | 16.76s | 16.76s | 8.31 | 3,047 | 17.69s |
| 60K 目标，c18 | — | 0 | — | — | — | — | 0s |

- **8K c18：18/18 全部 200**，TTFT p50 14.05s、p99 21.92s。
- **60K c18：18/18 全部 429**（`admission_queue_timeout`），即 32GB 下的容量边界，未伪装为成功。
- 完成 tokens 偏少是模型在 `max_tokens` 预算内提前结束，不是链路截断。

## 32GB 容量结论

- `max_model_len=69632` 时 vLLM 拒绝启动：需要 **5.03 GiB KV**，可用仅 **4.65 GiB**（`gpu_memory_utilization=0.95`），估算最大长度 **64000**。
- 因此 **64K 输入 + 2K 输出在 32GB + 22.2GB 权重下不可行**；本次把上限降到 64000，字符近似下实际送入 53.8K tokens。
- 60K 并发 18 直接被准入拒绝（429），与 KV 估算一致。

## 功能矩阵

只读命令在模型下载期间先跑过一轮（`docs` 未提交的原始输出在实例 `/root/autodl-tmp/gpu5090/functional/`）：

- `--help`、`gpu`、`cuda-plan`、`host-kv-plan`、`mtp-plan`、`optimization-plan`、`admission-plan`、`service-plan`、`backend-plan`、`tuning-grid`、`config show`、`systemd-unit`、`status` → 退出码 0
- `preflight`、`recommend`、`inspect`、`conversion-template`、`service-install`、`release-status` → 退出码 2（当时配置尚未写入模型路径 / 容器无 systemd / 无 release 目录）；这些是明确的不可用原因，不是通过
- `/v1/models`、`/v1/oryn/status`、`/metrics` 在启动成功后返回 200

## 发现的问题

1. **镜像自带 CUDA toolkit 12.8 无法编译 SM120 FlashInfer FP4 kernel**（阻塞启动）
   `nvcc` 12.8 不支持 `sm_120f`，FlashInfer 在 CUDA graph 捕获阶段 JIT 编译 `fp4_gemm_cutlass_sm120` 失败：
   `RuntimeError: Engine core initialization failed`。
   workaround：`VLLM_DISABLED_KERNELS` 禁用 FlashInfer NVFP4 linear kernel（改用预编译 CUTLASS），并 `attention_backend=TRITON_ATTN`；venv 里有 CUDA 13.5 `nvcc`，但未作为 `CUDA_HOME` 使用。

2. **32GB 显存容不下 69632 上下文**：见上，KV 缺口约 0.38 GiB；`gpu_memory_utilization` 从 0.85→0.95 只把可用 KV 从 3.08→4.65 GiB。

3. **前缀缓存压力会阻塞后续准入**：60K 请求后 `reason=resource_pressure`，空载时新的视觉请求仍返回 `429 admission_queue_timeout`；本次 5090 VLM 因此未完成。

4. **MTP 接受率指标未取到**：`/v1/oryn/status` 返回 `mtp: {"status":"no_new_drafts"}`，后端 `spec_decode_*` 指标未在本轮短请求中产生；只有「spec 已加载、固定深度 1」的结构证据。

## 本轮之后已落地的防复发改动

- `oryn cuda-plan` / `preflight`：SM120 + NVFP4 + toolkit <12.9 + FlashInfer 在加载前失败，
  并给出 `flashinfer-cubin` / CUDA ≥12.9 / 禁用 kernel + TRITON_ATTN 三条处置路径
- `oryn serve --attention-backend`：不再需要手改配置或依赖环境变量
- `tools/gpu_load.py --tokenizer`：按真实 tokenizer 构造精确长度，并记录 `finish_reason`
- `tools/gpu5090_model.sh`：`.part` 单写者 + size/SHA256 校验 + 原子改名
- `tools/gpu5090_fetch.sh`：先打包校验再可选 `--shutdown`，避免断连丢证据或忘记关机

## 未验收

- 64K 输入（被 32GB KV 上限阻断；实际 53.8K）
- MTP ON/OFF 配对与接受率/加速比
- Ultra 模式
- FP4/INT4 + FP8 KV 组合（本轮 KV 全部为 BF16）
- 5090 上的 VLM 推理（被 429 资源压力阻断）
- session KV observe 的 D2H/H2D 指标（日志确认 spec 加载，未取到计数器）
- c32 及以上（按用户要求取消）
- 原生 FP4 计算 kernel（本次实际走预编译 CUTLASS/NVFP4 + Marlin 回退链，FlashInfer JIT 被禁用）

## 证据位置与实例状态

- 实例路径：`/root/autodl-tmp/gpu5090/`（各场景 JSON、`functional/`、`serve-tail.log`、`backend-metrics.txt`、`model-sha256.txt`）
- **实例在 2026-11-22 13:49 左右被远端断开（SSH 端口仍可连但立即关闭），未执行 `shutdown -h now`，也未把原始 JSON scp 回本地。**
- 需在 AutoDL 控制台确认实例是否已关机；若仍在运行，应先取回上述目录再关机，避免继续计费。

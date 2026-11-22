# RTX 5090 32GB 验收计划

> 目标：在 Blackwell（sm_120）上跑通 `oryn` 全功能、MTP、Ultra 与极限吞吐，并如实记录容量边界。
> 不克隆旧实例；代码用 scp 包，模型重新下载。

## 0. 环境

| 项 | 要求 |
|---|---|
| GPU | RTX 5090 32GB，compute capability **12.0** |
| 驱动 | **≥ 580（CUDA 13.0）**；最低 570（CUDA 12.8） |
| 系统 | Ubuntu 22.04，数据盘 ≥ 50GB |
| 网络 | ModelScope 可达；开启 `/etc/network_turbo` 后 CDN 约 12MB/s |
| 版本 | vLLM 0.32.0，torch 2.13.0+cu130（驱动 <580 时改用 cu128 重建） |

### 启动前检查（NVFP4 + Blackwell）

`oryn cuda-plan` / `preflight` 现在会识别 SM120 + NVFP4 + CUDA toolkit <12.9 + FlashInfer
组合：这是已知的 JIT 失败路径，未缓解时启动前直接报错，不再等权重加载完才失败。
缓解方式二选一：安装 `flashinfer-cubin`（预编译 kernel）或 CUDA toolkit ≥12.9；
临时替代是禁用 FlashInfer NVFP4 linear kernel 并指定 `--attention-backend TRITON_ATTN`。

### 初始化（不 clone 实例）

```bash
# 本地：打包代码（7.6MB，不含 upstream 归档）
git archive origin/main | tar -x -C /tmp/oryn-slim && rm -rf /tmp/oryn-slim/upstream/archives
tar czf /tmp/oryn-slim.tar.gz -C /tmp/oryn-slim .
scp -P <port> /tmp/oryn-slim.tar.gz root@<host>:/root/autodl-tmp/

# 远端
bash /root/autodl-tmp/gpu5090_setup.sh      # venv + vllm 0.32.0 + 项目 + ninja
bash /root/autodl-tmp/gpu5090_model.sh      # ModelScope 加速下载 27B INT4
```

## 1. 功能矩阵（`oryn` 全部命令）

| 组 | 命令 | 预期 |
|---|---|---|
| 只读规划 | `--help`、`gpu`、`cuda-plan`、`host-kv-plan`、`mtp-plan`、`optimization-plan`、`admission-plan`、`service-plan`、`backend-plan`、`inspect`、`preflight`、`recommend`、`tuning-grid`、`conversion-template`、`config`（显示） | 结构化输出或明确的不可用原因，无 traceback |
| 生命周期 | `serve`、`start`、`status`、`stop`、`dashboard` | 状态机可观测；dashboard 8008 可访问 |
| 容器不适用 | `service-install`、`systemd-unit`、`release-*` | 记录为容器/无 systemd 不适用，不伪装通过 |
| 数据/模型 | `download`、`safety-download`、`convert` | 本次用手动 ModelScope 下载；convert 需源权重，标记未执行 |

每个命令记录：退出码、关键输出、耗时、是否适用。

## 2. 基线

```bash
oryn serve --model /root/autodl-tmp/models/qwen38-27b-nvfp4-fp8 \
  --config /root/autodl-tmp/oryn/examples/gpu-5090.json \
  --mode standard --max-num-seqs 32 --no-system-prompt
```

模型：`primitive-ai/Qwen3.8-27B-mixed-NVFP4-FP8`（compressed-tensors 0.13.1；self-attn 与前 8 层 linear_attn 为 FP8 W8A8，其余 linear_attn/MLP 为 NVFP4 W4A4；MTP、vision、norm、embedding 不量化）。权重约 22.2GB，32GB 下约剩 7GB 给 KV/激活，64K c1 已接近上限。

配置要点：`max_model_len=69632`（64K 输入 + 2K 输出，留 tokenizer 余量）、`retention=kv`、`session_kv_mode=observe`、`cpu_kv_cache_gib=8`、`vision_enabled=true`、MTP 固定深度 1。配置见 `examples/gpu-5090.json`。

验证：`phase=ready`、`/v1/models`、VLM 单图请求、spec 加载日志。

## 3. 极限吞吐矩阵

固定：输入 **65536** tokens，输出 **2048** tokens，temperature 0。

| 并发 | Standard | Ultra | 记录 |
|---:|---|---|---|
| 1 | ✅ | ✅ | TTFT P50/P99、总耗时、输出 tok/s、总 tok/s、显存峰值 |
| 2 | ✅ | ✅ | 同上 |
| 8 | 预计容量受限 | 预计容量受限 | 成功/429/中断、是否排队、KV 使用率 |
| 18 | 预计容量受限 | 预计容量受限 | 同上；**本项目容量上限**，c32 及以上已取消 |

容量估算：混合注意力约 64KB/token（BF16 KV），64K 单请求约 4GB；c8 ≈ 32GB、c18 ≈ 72GB。**c8/c18 预期撞 32GB 容量上限**，测试目标是记录行为而非通过。

补充曲线（用于调度/Ultra 对比，避免只看到容量失败）：输入 8192 / 输出 512，c1/c8/c18。

指标：TTFT P50/P99、输出吞吐、总吞吐、429 数、取消数、显存峰值、`vllm:kv_cache_usage_perc`、`vllm:num_requests_waiting`。

压测命令（`tools/gpu_load.py`）：

```bash
export BUDIAN_API_KEY=<key>
for c in 1 2 8 18; do
  .venv/bin/python tools/gpu_load.py --input-tokens 65536 --output-tokens 2048 \
    --tokenizer /root/autodl-tmp/models/qwen38-27b-nvfp4-fp8 \
    --concurrency "$c" --output /root/autodl-tmp/gpu5090/64k-c$c.json
done
# 8K 对照曲线
for c in 1 8 18; do
  .venv/bin/python tools/gpu_load.py --input-tokens 8192 --output-tokens 512 \
    --tokenizer /root/autodl-tmp/models/qwen38-27b-nvfp4-fp8 \
    --concurrency "$c" --output /root/autodl-tmp/gpu5090/8k-c$c.json
done
```

工具输出：成功/429/传输错误分类、TTFT P50/P99、输出与总 tok/s；失败不会被吞掉。

## 4. MTP

> VLM 在吞吐矩阵之前跑；默认跑完重启一次（`ORYN_RESTART_AFTER_VLM=0` 可关闭），避免前缀缓存占用污染 8K c18 的准入。

| 组 | 配置 | 记录 |
|---|---|---|
| OFF | `mtp_enabled=false` | 基线吞吐、TTFT、输出 |
| Fixed | 自动（hybrid → fixed depth 1） | 同上 + `mtp.acceptance_ratio`、drafts/accepted |

**必须各自独立重启，不能把 Ultra 与 MTP OFF 合并成一轮**，否则 MTP 与调度变量混在一起。
脚本已经按这个顺序拆开：

```bash
bash /root/autodl-tmp/gpu5090_phase1.sh          # Standard + MTP 计划值（VLM → 重启清 KV → 吞吐/长上下文）
bash /root/autodl-tmp/gpu5090_phase2_mtp_off.sh  # Standard + --no-enable-mtp，只跑 8K c1/c8/c18
bash /root/autodl-tmp/gpu5090_phase3_ultra.sh    # Ultra + MTP 计划值
```

每次请求都会记录 `output_sha256`；配对比较用：

```bash
.venv/bin/python tools/gpu_compare.py --on  /root/autodl-tmp/gpu5090/8k-c1.json \
                                     --off /root/autodl-tmp/gpu5090/mtpoff-8k-c1.json \
                                     --output /root/autodl-tmp/gpu5090/mtp-pair-c1.json
```

`identical_outputs=false` 会明确列出不一致的请求下标，不会被吞吐数字掩盖。
只有配对完成且输出一致时，才记录吞吐差异；不用接受率代替加速结论。

## 5. Ultra vs Standard

同一 8K 负载（c1/c8/c18）分别跑 Standard（`gpu5090_phase1.sh`）与 Ultra（`gpu5090_phase3_ultra.sh`）：
- 实际在途请求数 vs `max_num_seqs`
- 429/排队、TTFT、吞吐、恢复步长
- 64K c18 下 Ultra 的准入行为（预期拒绝/排队）

## 6. Session KV observe

- 引擎日志包含 `Loading out-of-tree offloading spec 'SessionKVOffloadingSpec'`
- 请求后出现 `session KV observe: N due plans`（60 秒限频）
- 阶段结束自动运行 `tools/gpu_session_kv_check.py`：比较 `/metrics` 前后快照，
  要求 `store_bytes` 增长、无 `allocation_failure`，并核对 serve 日志中的 spec 加载行；
  结果写入 `session-kv-check.json`，只有 spec 加载而没有搬运会明确判为不通过
- `vllm:kv_offload_store_bytes_total` > 0；压力后 `CPU_to_GPU` > 0

## 7. 证据与收尾

- 每阶段 JSON：`/root/autodl-tmp/gpu5090/<phase>.json`（`--tokenizer` 记录精确 prompt token 数与 `finish_reason`）
- `nvidia-smi`、`/metrics`、serve 日志、模型 config/index SHA256
- 最终报告：`docs/gpu-5090-acceptance-<date>.md`
- **完成或中止后立即取回并关机**：本地执行
  `ORYN_GPU_HOST=<host> ORYN_GPU_PORT=<port> tools/gpu5090_fetch.sh docs/audit-gpu-5090 --shutdown`
  （先打包校验再关机；脚本不会在空归档时继续）

## 8. 时间盒

| 阶段 | 预计 |
|---|---:|
| 环境 + 模型 | 60–90 min |
| 功能矩阵 | 15 min |
| 基线 + VLM | 20 min |
| 8K 吞吐/Ultra | 30 min |
| 64K 吞吐 | 40–60 min |
| MTP 配对 | 30 min |
| 收集 + 关机 | 15 min |

**中止条件**：同一阶段 15 分钟无新增有效证据 → 收集现场、记录阻塞、关机，不用重试掩盖。

## 9. 明确不承诺

- 32GB 下 64K × c18 可运行
- FP4 权重路径（当前模型是 INT4；需要 FP4 检查点才能验收）
- 264K 长上下文
- 模型质量或长时间稳定性

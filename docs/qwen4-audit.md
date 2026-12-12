# Qwen4 专用优化实现独立审计（task-8）

状态：**有条件通过（1 个 CI blocker，功能面无 blocker）**
审计时间：2026-12-05。审计者未参与本轮业务实现；只读代码 + 跑测试，只写本文件。

审计对象：已提交 `67023fe`（vLLM pin 升级）+ 工作树全部未提交改动
（`git status --porcelain`：61 个已跟踪文件修改 + 12 个未跟踪交付文件）。

---

## 0. 结论

| 项 | 结果 |
| --- | --- |
| 全量 CPU 测试 | **675 passed / 18 skipped / 8,454 subtests passed / 0 failed**（203.71s） |
| Qwen4 专项测试（单跑） | **108 passed / 0 skipped / 63 subtests** |
| "不假装可用" 四连查 | **全部通过**（engine_support 旧 False/新 True；adaptive 族级关闭；four_bit_route 10/10 supported 均 pending；native_loading 明确拒绝） |
| 事实数字与取证文档 | **全部精确一致**（KV/PLE/线性状态/上下文/MTP） |
| git 越界 | 历史 `docs/audit-*`、`delivery/`、`licenses/` **未被改**；12 个 `??` 全部为正当交付；无冲突标记/TODO |
| CLI / argv / validate_adaptive_cpu | **通过**（独立复跑，见 §4） |
| CI 工作流 | heredoc 与 `GITHUB_OUTPUT`/id 引用**语法与逻辑正确**（本地模拟通过） |
| **CI 门禁** | **1 个 blocker**：`tools/audit.py` 的 3 条上游契约未适配新快照 → 新的 `cpu-audit.yml` 审计步骤会 `SystemExit(1)` |

**判定：有条件通过。** 代码实现与测试事实面无 blocker；但合并前必须修 `tools/audit.py`
（否则 CI 第一个审计 job 必红，与"CI 全绿"的交付前提矛盾）。另有 2 个 P2 口径不一致、
2 个 P3 表述/记录问题，不阻塞合并但建议同批处理。

---

## 1. 测试结果（item 1）

命令（全量只跑一次，未重复）：

```
python3 -m pytest tests/ -q --ignore=tests/test_awq_chunked_patch.py --ignore=tests/test_awq_moe_channel_patch.py
→ 675 passed, 18 skipped, 8454 subtests passed, 1 warning in 203.71s (exit 0)
```

- `test_service.py` 的 ProcessTests **本次未复现偶发失败**，无需归因复跑。
- 18 个 skip 全部来自环境门控：`tests/test_conversion.py:43`（未装 conversion numeric extra）、
  `tests/test_service_profile.py:52`（gateway stack 不可用）；**没有** Qwen4 相关用例被跳过
  （Qwen4 六个测试文件单跑：108 passed / 0 skipped / 63 subtests，3.07s）。

## 2. 事实一致性（item 2）：文档数字 vs 代码实测

实测方式：直接调用 `budian/model_profile.py`/`budian/hardware.py` 的公开函数。

| 事实 | 文档来源 | 文档值 | 代码实测 | 结果 |
| --- | --- | --- | --- | --- |
| KV（BF16 / FP8）每 token | qwen4-model-facts §2、matrix §1.2 | 20,480 / 10,240 B | `kv_geometry(2)=20480`、`kv_geometry(1)=10240` | ✅ |
| 线性状态（无 MTP） | matrix §1.3 | 64,536,576 B | `linear_state_accounting(profile, Config(mtp_enabled=False))=64536576` | ✅ |
| 线性状态（MTP=3） | matrix §1.3 | 66,060,288 B | `=66060288`（GDN 64,389,120 + PLE 147,456 + MTP 1,523,712） | ✅ |
| PLE 表 20.48B 元素 | facts § | bf16 40.96 / fp8 20.48 / nvfp4 11.52 GB | `ngram_host_bytes()` 分别 40,960,000,000 / 20,480,000,000 / 11,520,000,000 | ✅ |
| native context | facts §1 | 1,048,576 | `native_context=1048576` | ✅ |
| MTP 层数 | facts §2 | 1 | `mtp_layers=1` | ✅ |
| 注意力层构成 | matrix §1.2 | 10 full / 30 linear | `full_attention_layers=10`、`linear_attention_layers=30` | ✅ |
| 官方 FP8/权重基线 | recipe | 39.7 GB / host 20.5 GB | `engine.gpu_weight_bytes=39_700_000_000`、`host_ngram_bytes=20_500_000_000` | ✅ |

代码里未发现"证据里没有的 flag/版本/数字"：`--attention-config.indexer_kv_dtype` 与
`--disable-flashinfer-autotune` 都在新上游有实现依据：后者由 `--enable-flashinfer-autotune` 的
`EnableDisableAction` 派生为反义别名（见 `docs/vllm-upgrade-diff.md` §6.4 的静态审计）。
`vllm/vllm-openai:qwen4`、`937ab38` 与 `docs/qwen4-vllm-support.md` 一致。

## 3. "不许假装可用" 四连查（item 3）——全部通过

1. **engine_support**（`budian/model_profile.py`）：对 `/root/workspace/vllm-diff/old` 返回
   `provides_support=False, reason=qwen4_moe_alias_missing`（missing：
   `qwen4_moe_alias`, `qwen4_moe_config_adapter`, `tool_call_parser`, `reasoning_parser`）；
   对 `new` 返回 `provides_support=True, reason=supported`。对无 engine 要求的 profile 返回 `None`。
   假阳性已修：判据是 registry 别名 + `transformers_utils/config.py` 的 `qwen4_moe` 适配 +
   parser 注册键，**不再是路径存在性**。
2. **speculation / MTP**：`qwen4_moe` 走固定深度计划，在 `speculation.py:203-207` 直接
   `result['adaptive_disabled']='qsa_pending_verification'` 并 `return`，**早于** 第 229 行的
   `spec["enable_adaptive_verification"]=True`，因此 Qwen4 不可能写入该键；`mtp_enabled=false`
   的禁用 reason 由同一 `selection()` 给出。
3. **four_bit_route**（`budian/int4.py`）：10 处 `_route_result(True, …)`（:322,326,330,343,359,
   365,370,376,381,383）**全部**带 `pending=True`；`docs/…` 与代码一致，不会把 4-bit 路线说成可用。
4. **native_loading**（`budian/model.py`）：Qwen4 非原生 4-bit 布局返回
   `supported=False, status='rejected', reason='qwen4_4bit_layout_not_natively_loadable'`
   （AWQ/GPTQ 为 `qwen4_exp_has_no_awq_gptq_adapter`）；可识别格式返回
   `status='reserved_unverified'`, `validation_scope='excluded'`, `pending_verification=True`；
   8-bit 声明保持 engine-native 返回 `None`。

## 4. 关键 CLI / argv / 上游数学（item 8）——通过（独立复跑）

```
python3 -m budian.cli profile                → exit 0，status=pending_model_configuration（无配置不崩）
python3 tools/validate_adaptive_cpu.py --upstream /root/workspace/vllm-diff/new --output /tmp/av-audit.json
→ exit 0，status=pending_verification；allocation 项标 triton_launcher_requires_gpu（不假装跑过）
```

独立合成 Qwen4 `config.json` 后直接调 `runtime.command()`（不依赖测试代码断言）：

```
kv-cache-dtype = nvfp4 | max-model-len = -1 | engram-config = {"cpu_offload": true}
--attention-backend 不存在 | --speculative-config 未重复 | env = {VLLM_USE_RUST_FRONTEND: 1}
```

与 `tests/test_qwen4_serve.py` 的 45 个用例/229 条断言一致；`--engram-config` 只在
`profile.engram`（Qwen4 PLE）时注入，非 PLE 模型测试也断言了"绝不传"（:134-170）。

## 5. 问题清单

### BLOCKER（合并前必须修，0/1 已修）

**B1. `tools/audit.py` 的 3 条上游契约未适配新快照 → 新 CI 审计 job 必失败**
- 证据：用该工具自身的 `source_contract()` 跑 `/root/workspace/vllm-diff/new` → **24 项中 3 项 FAIL**；
  `tools/audit.py` 末尾 `if any(value is False for value in checks.values()) … raise SystemExit(1)`，
  而新 `.github/workflows/cpu-audit.yml` 的 `Audit code and pinned upstream contracts` 步骤
  正是带 `--upstream` 调用它 → 该 step 退出码 1。
- 三处过期契约：
  1. `tools/audit.py:19-22`：`ModelOptMxFp8Config.__init__` 期望 3 参，新上游追加
     `moe_quant_algo: str | None = None`（`vllm/model_executor/layers/quantization/modelopt.py:1307`）。
  2. `tools/audit.py:38`：断言 `self.is_k3_situ_int4_gfx942`，新上游仅保留
     `self.is_k3_situ_aiter`（`mxfp4.py:531-539`，属性已删除）。
  3. `tools/audit.py:104`：断言调度器含 `self.manager.complete_load(`/`complete_store(`，
     新上游改为 `commit_hits` + `manager.on_step_end(StepEndContext)` +
     `on_schedule_end`（`offloading/scheduler.py:1068,1255,1621,1787`）。
- 建议：按上述三点更新契约字符串（与 `docs/vllm-upgrade-diff.md` §5⑥ 一致）。

### P2（口径/记录不一致，建议同批处理）

**P2-1. `hardware.recommend()` 的上下文估算没有跟随 SM120 的 NVFP4→FP8 回退**
- `budian/hardware.py:252-306`（`kv_dtype_accounting`/`profile_kv_geometry`）用**声明** dtype
  （recipe 默认 nvfp4）算 `kv_bytes_per_token`；`_nvfp4_kv_policy` 只在报告里附加
  `qsa_nvfp4_kv_unsupported_on_sm120`，**不改变**估算值。
- 实测（合成 Qwen4 report + `free_mib=29000, cap=12.0`）：`kv_geometry.kv_cache_dtype='nvfp4'`、
  `kv_bytes_per_token=5689`，而 `docs/qwen4-hardware-matrix.md` §0/§1.2 明确 5090/sm120 只能用
  fp8 KV（10,240 B/token）。两者相差 ≈1.8×，属于**偏乐观**的用户可见数字。
- 建议：估算改用 `effective_kv_dtype()` 的结果（或在 geometry 中同时输出
  `declared` 与 `effective` 两列，sm120 用 fp8 计算上下文）。

**P2-2. `recommend()` 的容量口径与硬件矩阵 §0 的假设不一致**
- `budian/hardware.py:422-429`：`budget = min(free, total*gpu_target)*0.8`；
  `weights_baseline` 固定取 recipe FP8 的 39.7 GB（即使 checkpoint 更小，`report.weight_bytes`
  只用于"超过基线"告警）。
- 实测 4090 48GB + `kv_cache_dtype=fp8`：`kv_budget_bytes_after_weights_and_state=-5.95 GB`、
  `context=0`；而 matrix §0 写 4090 "FP8 放得下（余 5.67 GiB）"、1M 需 nvfp4 KV。
  同理 matrix 里"5090 4-bit ≈17.0 GiB → fp8 KV ≈1.13M"无法用 `recommend()` 复现
  （基线仍按 39.7 GB 扣）。文档已标注"源码级推算/未上机"，但两套口径并存会误导选卡。
- 建议：统一 reserve/权重基线口径，或在文档表头注明"矩阵用 free−37.0−2.0 GiB 假设，
  `hardware.recommend` 用 0.8×budget + recipe FP8 基线，二者数值不同"。

### P3（表述/记录，小）

**P3-1. `tests/test_qwen4_serve.py:98-101` 的注释事实错误**
注释称 `"auto"` 不是合法 argv 值。实测上游**接受**：`vllm/engine/arg_utils.py:406-408` 给
`--max-model-len` 指定 `human_readable_int_or_auto`，后者把 `'auto'` 与 `'-1'` 都映射为 −1
（`vllm/utils/argparse_utils.py:77-89`）。Oryn 传 `-1` 行为正确，只是注释与
`docs/vllm-upgrade-diff.md` 的同类表述需要更正为"上游同时接受 `auto`/`-1`，Oryn 统一用 `-1`"。

**P3-2. `docs/linux-build/vllm-cuda.json` 属于被改写的历史构建记录**
`git diff` 显示 `source`/命令从 `ecd1e125…` 直接替换为 `1c6a23c…`（`executed: false` 未变），
`note` 已补"使用当前锁定快照"说明。无虚假"已执行"声称，但按"GPU 验收记录不得被改"的
审计口径，建议恢复原记录并在新文件/独立段落记录新快照，或明确标注该记录已被编辑。

## 6. git 越界与交付物审查（item 6）——通过

- 越界检查：`docs/audit-0.3.0 … docs/audit-0.8.0`、`docs/audit-blackwell-host-kv`、
  `docs/audit-gpu-2026-11-22`、`docs/audit-redesign`、`delivery/`、`licenses/` **均无改动**（空 diff）。
- 12 个未跟踪文件全部是正当交付：`budian/model_profile.py`、5 个 `docs/qwen4-*.md`、
  `docs/vllm-upgrade-diff.md`、`tests/test_{model_profile,model_profile_repos,qwen4_mtp,qwen4_serve,session_kv_spec}.py`；
  无 `git check-ignore` 命中的垃圾文件。
- 无冲突标记（`<<<<<<<`/`>>>>>>>`）、无 TODO/FIXME 残留；`budian/session_kv_manager.py`
  确实按新协议升级（`_accepts_keyword` 探测 + `trigger` 转发 + `on_step_end` + `commit_hits`），
  与 `docs/blackwell-host-kv.md` 的描述一致；`budian/rtx_kernels.py:86` 已改为
  `getattr(method, "is_k3_situ_aiter", False)` 并保留旧符号探测。

## 7. 新增测试质量抽查（item 7）——未发现"假断言"

抽样统计：`test_qwen4_serve` 45 用例 / 229 断言、`test_qwen4_mtp` 15/74、
`test_model_profile` 25/129、`test_model_profile_repos` 6/10、`test_session_kv_manager` 57/162、
`test_vllm_plugin` 13/77。抽查的用例均断言**行为/数值**而非存在性，例如：

- `test_declared_nvfp4_kv_is_auto_selected_only_on_the_sm100_family`：对 10.0/10.1/10.3 断言
  argv 值、`policy.engine_supported=True`、`oryn_default_selected=True`；对 8.9/9.0/12.0/12.1
  断言回退 fp8、具体 reason 字符串与 `verification='pending_verification'`。
- `test_linear_state_accounting_matches_the_hardware_matrix`：断言 66,060,288 / 64,536,576 /
  65,044,480 与 GDN/PLE/MTP 分项字节。
- `test_qwen4_awq_is_rejected_while_legacy_awq_is_unchanged`：同时断言 Qwen4 拒绝原因与旧模型行为不变。
- 未发现仅 `assertIsNotNone`/仅 `assertIn(flag, argv)` 而无值/策略断言的"占位测试"。

## 8. 未覆盖风险（本机无 GPU / 无法启动引擎）

1. **未启动任何 vLLM 引擎**：`--engram-config`、`--moe-backend`、`--kv-cache-dtype` 等 argv 只覆盖到
   "构造正确"，上游是否接受这些组合（尤其 b12x/deep_gemm_mega_moe + Qwen4 + 4-bit）未实测；
   CI 的 `validate_adaptive_cpu` 也只到 pending。
2. **默认挂载未实机验证**：Qwen4 的 MTP=3 + `index_share`、PLE host 表（40.96/20.48/11.52 GB）、
   1M auto-fit 都要真实显存/内存与权重才能验证。
3. **CI 本身未真正运行**：本报告只本地模拟了 heredoc/`GITHUB_OUTPUT` 逻辑并静态确认 id 引用正确；
   `ruff`/`bandit`/完整 audit 流程（含 B1 修复后的退出码）需在 GitHub runner 上复验。
4. **P2-1/P2-2 的修正会影响文档数字**：若按建议改用 effective dtype 与统一容量口径，
   `docs/qwen4-hardware-matrix.md` 的 5090/4090 上下文数值需要同步重算（仍为估算）。
5. **four_bit_route 的 kernel 可用性**：`pending_verification=True` 的 10 条路线全部依赖未验证的
   上游 kernel/checkpoint 组合，本审计只验证"没有把 pending 说成 supported"。

---

## 9. 复现命令

```bash
# 全量测试（一次）
python3 -m pytest tests/ -q --ignore=tests/test_awq_chunked_patch.py --ignore=tests/test_awq_moe_channel_patch.py

# B1：用工具自身契约跑新快照
python3 - <<'PY'
import importlib.util, sys; from pathlib import Path
sys.path.insert(0, '.')
spec = importlib.util.spec_from_file_location('aud','tools/audit.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rows = m.source_contract(Path('/root/workspace/vllm-diff/new'))
print(len(rows), 'contracts,', sum(not r['matched'] for r in rows), 'failed')
PY

# 数字一致性
python3 - <<'PY'
from budian import model_profile as mp, hardware
p = mp.QWEN4_35B_A3B
print(p.kv_geometry(2)['kv_bytes_per_token_per_sequence'], p.kv_geometry(1)['kv_bytes_per_token_per_sequence'])
print(hardware.linear_state_accounting(p, None)['bytes_per_sequence'])
PY

# engine_support 旧/新
python3 - <<'PY'
from budian import model_profile as mp
p = mp.QWEN4_35B_A3B
for root in ('/root/workspace/vllm-diff/old/vllm','/root/workspace/vllm-diff/new/vllm'):
    r = mp.engine_support(p, root); print(root, r['provides_support'], r.get('reason'))
PY
```

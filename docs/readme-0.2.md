# Budian AI — AI CLI by vLLM

面向真实 FP8 基础权重与 Q/K/V/O、FFN、MTP LoRA 的 vLLM 控制层。当前交付包含本地决策中间件、架构调度候选策略和经过 CPU 测试的控制层，**不是已经完成 GPU 验收的混合量化推理系统**。没有硬编码模型仓库，没有改动 vLLM 源码。

仓库地址、版本、实际模型结构均为 **待配置**。不把 Qwen3.6 自动映射到其他 Qwen 实现，不生成虚构的吞吐、MTP 加速或显存结果。

## 安装与检查

```bash
python -m pip install -e .
budian --config budian.json init
budian gpu
```

按 [配置示例](examples/budian.json) 填写本地路径，或配置 `huggingface` / `modelscope` 的仓库 ID、不可变 revision、下载目录与磁盘预留量。相对路径以配置文件所在目录为基准。

也可直接通过 CLI 修改配置，修改前校验，原子保存；不会因无效值破坏原配置：

```bash
budian --config budian.json config show
budian --config budian.json config set repository.provider huggingface
budian --config budian.json config set repository.repo_id owner/model
budian --config budian.json config set max_model_len 131072
budian --config budian.json config set retention zdr
```

```bash
python -m pip install -e '.[huggingface]'
budian --config budian.json download
# 将 download 返回的实际路径填入 repository.path
budian --config budian.json inspect --full-hash --output inventory.json
budian --config budian.json inspect-adapter --path /path/to/lora --output adapter-audit.json
budian --config budian.json recommend
budian --config budian.json preflight
```

ModelScope 可安装 `.[modelscope]`，要求提供预期 SHA-256 清单。使用供应商 SDK 的下载缓存/续传能力；检查 safetensors 完整布局、分片索引及配置，可选/按供应商要求校验文件 SHA-256。HF 使用解析后的完整 commit。下载 SDK 流程尚未在真实仓库执行；磁盘预留是下限检查，并非完整容量证明。下载不执行仓库 Python 代码。

`inspect` 无须 PyTorch；输出每个真实张量的存储 dtype、形状、模块角色候选、精度候选和未验证内核状态。角色候选只用于人工审查，不能直接用于量化。`inspect-adapter` 读取实际 LoRA target_modules、r/alpha、DoRA/rsLoRA 和 modules_to_save，报告张量名称匹配；不宣称这些匹配已证明可正确合并。

## 加载与服务

安装经过目标 GPU 验证的 PyTorch/CUDA/vLLM 组合。完整、未经改动的 vLLM 固定 commit 源码随本次备份提供；项目没有声称 GPU 验收过某个 vLLM 发行版；上游源码调研快照见 [架构说明](docs/architecture.md)。不要将所有包直接升级到最新后视为验收通过。

`preflight` 会生成待核对的 `expected_environment` 和实际启动命令。按照 [验收流程](docs/validation.md) 在隔离环境验证，再填写 [证据格式](examples/evidence.template.json)。占位值必须来自真实结果；不得批量改成 passed。

```bash
export BUDIAN_API_KEY='replace-with-a-long-random-secret'
budian --config budian.json preflight
budian --config budian.json start
budian --config budian.json status
budian --config budian.json stop
```

`start` 必须通过模型指纹、版本/驱动/GPU、配置、逐张量精度表和质量验证门禁。实际加载沿用检查点的量化元数据，`--dtype` 只指定配置的运行 dtype，**不会把 FP8 权重转换成 MXFP8，也不会执行 LoRA 合并**。当前没有通用自动合并/转换命令：缺少真实 FP8 缩放、专家布局和 LoRA 结构时，实施这种转换会违反模型定制要求。

前端默认 `127.0.0.1:8000`；后端限 loopback 且使用每次启动生成的内部密钥。设置 host 可用于局域网；跨不可信网络应由部署方提供 TLS。OpenAI 客户端使用 `/v1` 和环境变量中的 API key。当前支持 `/v1/models`、`/v1/chat/completions`、`/v1/completions` 和 `/health`，含 SSE 流式、采样默认值、错误格式及 429。不是 OpenAI 全量 API 的实现。限制 n=1、单 prompt，以保证并发计数准确。

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $BUDIAN_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"budian","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

图片输入仅接受 Base64 data URL 的 PNG/JPEG/WebP；默认关闭。必须先验证实际视觉权重及后端能力才能启用。MTP 默认关闭，也必须独立验收后启用。本地决策模型的安装、超时放行和硬件策略见 [0.2.0 适配说明](docs/gpu-and-local-decision.md)。

## 缓存和隐私

| 模式 | 请求日志 | 跨请求前缀缓存 |
|---|---|---|
| `logs_and_kv` | 写入受限权限的 requests.jsonl | 启用，需隔离/清理验收 |
| `kv` | 不写入 | 启用，需隔离/清理验收 |
| `zdr`（默认） | 不写入 | 禁用 |

缓存为 GPU 优先，压力回收使用 vLLM 原生块管理；没有增加 CPU/磁盘 KV offload。TTL 默认 900 秒，最大 3600 秒，以**全局缓存周期**计时，并非每条会话滑动 TTL。到期后停止新接单，等待在途请求排空，调用后端 reset。空闲时约每 5 秒检查一次。长请求可能使实际清理晚于 TTL；不能声称最长一小时内物理擦除。

保留模式可使用 `X-Budian-Session` 显式复用同一缓存命名空间；未提供时每次请求独立。网关生成 HMAC cache_salt，拒绝客户端直接传入 cache_salt。当前认证模型为单一 API key、单一信任主体；会话头不是多租户身份认证。不同租户必须分开部署或扩展身份映射并重新验证。

模型若含线性注意力、递归/状态空间状态，prefix reset 不一定覆盖所有缓存。保留模式启动要求实际验证 `state_cache_coverage`，不能仅用 Transformer KV 推算显存。ZDR 禁止请求/访问日志、关闭前缀缓存及遥测、禁用 core dump；后端输出丢弃。进程仍需 RAM/GPU 中的临时请求状态。OS swap、外部代理日志、APM、GPU 内存物理清零不在本实现保证内。切换 ZDR 不会自动删除以前已明确开启的日志。

## 测量与交付状态

```bash
python -m unittest discover -s tests -v
python -m budian.benchmark --cases /path/to/tokenizer-verified-cases.jsonl
```

性能语料每行 `{"messages":[...],"input_tokens":32768}`，计数必须使用实际 tokenizer 和 chat template。默认覆盖输入 32K/64K/96K/127K 与并发 4/8/16/32/64，最后一档为总上下文 128K 留出 1024 输出 token。需要逐档设置并验证服务容量。报告记录请求失败、HTTP TTFT、近似 TPOT、实际 usage 吞吐、预热结果、采样显存峰值；不保存提示词或输出文本。

当前 CPU 验证和未完成项详见 [验证报告](docs/validation.md)。要继续完成模型特定路径，需要 FP8 基础仓库及 commit、LoRA 权重/训练配置、合并约定、目标 GPU 和隔离评测语料。**真实模块精度定案、转换产物、CUDA 内核、MTP 收益、128K 质量和 4–64 并发性能仍待实际验收。已执行真实 OpenJev-0.6B CPU 数值对照、decider-0.8b CPU smoke 和真实决策权重的超时中间件测试；这些结果不替代 GPU 和领域安全验收。**

## 编译、构建与备份恢复

交付包含 Python wheel、源码 tar.gz/zip、完整本地 Git bundle、SHA-256 清单、测试输出及构建记录。安装 wheel 使用 `python -m pip install budian_ai-0.2.0-py3-none-any.whl`；依赖需事先安装或允许 pip 下载。模型权重、CUDA/vLLM 和可选下载 SDK 不包含在安装包内。

```bash
# 从完整 Git 备份恢复源码与历史
git clone budian-ai.bundle budian-ai
cd budian-ai
python -m pip install -e .
# 使用本机已安装的 setuptools/pip 构建；运行测试、编译 Python 字节码、生成 wheel/sdist
python tools/build.py
```

此构建编译 Python 字节码并生成 Python 发行包，不包含 CUDA 原生内核编译。离线恢复 Git 源码不需要访问模型仓库。GPU 验收和正式环境依赖锁定完成后，才能制作对应硬件的 CUDA 运行镜像。

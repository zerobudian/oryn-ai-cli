# 安装、配置与运行

本项目是 vLLM 的控制层和量化插件，不是包含全部 CUDA 库的独立二进制。Python 3.11+、Linux；目标机器先安装相互匹配的 NVIDIA 驱动、CUDA PyTorch、vLLM 及所需 kernel 依赖。固定上游适配依据为 1c6a23c270ec8278efe23a0bdec04487c4718e5a（2026-12-05；上一锁 ecd1e125 为历史）；跨版本须复核内部 API。源码备份保留所有上游架构，不代表同一个 wheel 可以运行在所有卡上。

当前版本 0.6.0，完整入口见 [文档索引](README.md)，所有字段见 [配置参考](configuration.md)。推荐 RTX 4090、RTX 5090 或 RTX PRO 6000 Blackwell；我们的模型计划提供 INT4 和 FP4 版本，4090 面向 INT4，Blackwell 面向 FP4。模型尚未完成训练，仓库地址待配置，目标设备和权重尚需实测。KV 独立选择 BF16／FP8。[NVFP4](nvfp4-compatibility.md) 仅预留加载兼容，不在测试范围内。`--dtype bfloat16` 指激活 dtype，不是切换到整模型 BF16 发行版。

本页的 CUDA/vLLM 安装与命令针对 Linux/NVIDIA。Apple Silicon 新增独立 MLX 图文后端，使用可选依赖和原生格式；安装、命令、默认值与未验收项见 [Apple 专用说明](apple-silicon.md)。先运行 `oryn backend-plan` 查看配置选择。原始 vLLM 另有默认关闭的 [实验 MTP 补丁](../upstream/patches/README.md)，需要显式应用/构建/开启，不能直接视为性能提升。

SM120 默认要求 PyTorch CUDA 运行时在 12.8–13.0，优先选择匹配的 12.9 组合。`oryn cuda-plan` 不加载模型即可查看版本约束；没有运行时信息会明确报错，不通过 nvidia-smi 的兼容上限猜版本。完整 [5090 部署说明](autodl-5090-optimization.md) 区分运行时、驱动与编译工具链。项目不会自动升级/替换已有依赖。

Blackwell 优先推荐 NVFP4；没有适合的 NVFP4 产物/后端时，以另行导出的标准 FP4／MXFP4 检查点回退。recommend 显示此顺序，不自动替换 serve 指定的模型，也不宣称 NVFP4 已通过验证。

## 最短启动路径

```bash
python -m venv .venv
. .venv/bin/activate
# 在此环境先安装适合目标 GPU 的 PyTorch/vLLM，再安装本项目。
python -m pip install .
oryn gpu
oryn serve /absolute/path/to/merged-model --served-model-name budian \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 4
```

路径必须是已正确合并且结构受框架支持的检查点。首次运行自动保存配置并生成 .budian/api-key（0600），只打印密钥文件路径。不要将该文件提交到仓库。默认监听 127.0.0.1:6006；局域网可设置 --host 0.0.0.0，客户端仍需密钥。Ctrl-C 结束前台服务。主模型仓库目前待配置，没有预设私有权重或替代模型。

OpenAI SDK 示例（需另外安装 openai）：

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:6006/v1",
                api_key=Path(".budian/api-key").read_text().strip())
response = client.chat.completions.create(
    model="budian", messages=[{"role": "user", "content": "你好"}])
print(response.choices[0].message.content)
```

## 仓库与持久配置

主模型训练尚未完成，默认 HF／MC URL、Repo ID、版本和权重路径为空。远程下载默认 provider=auto，先检测两站连通性，优先 HF，网络不可用时才尝试明确配置的 MC（魔搭社区）镜像。详细字段、校验要求与手动覆盖见 [模型下载](model-download.md)。下面显式设置 huggingface 是只使用 HF 的示例；希望自动回退时设为 auto 并填写独立的 MC 仓库、版本与校验清单。

```bash
oryn init
oryn config set repository.provider huggingface
oryn config set repository.repo_id owner/model
oryn config set repository.revision COMMIT
python -m pip install '.[huggingface]'
oryn download
oryn config show
oryn preflight
```

上面 init 用于尚无 budian.json 的新目录；serve 已创建配置时不要重复 init。HF serve 的 Repo ID 和 revision 也可直接传入，解析固定 commit 并保存。ModelScope 使用 provider=modelscope、相应 SDK 以及必要的 SHA256 清单；本地目录使用 provider=local 和 repository.path。配置中的相对路径以配置文件目录为基准。通过 repository.download_dir/min_free_gib 配置下载位置和磁盘预留。

后台 start/status/stop 使用同一配置。start 前需在终端设置 BUDIAN_API_KEY，或使用前台 serve 自动密钥流程。配置与基础检查可以离线执行；下载需要对应服务网络权限。

## 精度、GPU 与转换

```bash
oryn inspect --full-hash --output inventory.json
oryn recommend
oryn optimization-plan
oryn tuning-grid
```

recommend 仅提供受限的单卡 full-attention KV 估算；维度不合法或不能整除时不给误导估算。Blackwell 策略按实际设备探测，Ada auto 使用 portable 兼容路径，不假设改装双倍显存会增加算力。参数是未测量候选，没有吞吐保证。`--no-rtx-architecture-optimization` 关闭专项路径；其他架构沿用原策略。专项路径当前拒绝未验证的 IPC 预处理权重缓存，避免 backend 布局混用；请求 KV Cache 不受这项禁用影响。

自定义 FP8+LoRA 转换须按真实 tensor/scale、模块和合并方式填写显式 recipe，不能靠名称猜测：

```bash
python -m pip install '.[conversion]'
oryn conversion-template --adapter /path/to/adapter --output recipe.json
# 填写并核对实际 recipe 后：
oryn convert --recipe recipe.json --adapter /path/to/adapter --output /path/to/new-model
```

详见 conversion.md。MXFP4 用于受支持的 MoE 方法；MXFP4 linear 不支持。权重 MXFP8、基础 FP8 与 FP8 KV 是不同概念。显式 BF16 KV 要求 BF16 activation；FP8 KV 需要实际 backend 和缩放质量验证。128K 可配置为131072，但必须由真实模型配置和显存支撑，不自动扩展 RoPE。

## 兼容 API、缓存与本地决策

默认 compatible 模式处理常见 SDK 非关键字段、工具表示和参数别名；严格模式可配置。协议损坏、歧义工具关联和非法资源限制仍报错，过载返回429。Responses 是无状态子集，不支持 previous_response_id、后台会话或内置 web_search。工具/思考 parser 必须符合实际 chat template。

strict 对 Responses 原始字段也生效。无法编码的 Unicode 在进入后端前返回400。`/health` 在后端故障、资源保护或缓存维护待完成时返回503，不能只看后端进程还活着来判断服务可接收请求。

默认 ZDR 允许内存 KV，但不写请求内容；data_retention 显式记录请求日志。GPU-only 全局周期默认600秒；精确的按会话命中重置仍待实现，见 [ZDR 与内存 KV](zdr-memory-kv.md)。在途请求可能推迟清理，不是完整会话快照或显存物理擦除。

```bash
oryn config set retention kv
oryn config set cache_ttl_seconds 900
```

OpenJEV 已移除，旧 `openjev_06` 配置会报错而不会自动改用其他模型；保留的 decider 默认关闭，ZDR 和 Ultra 不允许开启。MTP/视觉需要真实模型支持并独立验证，当前没有私有模型验收结论。

## 审查、构建与问题定位

Linux 可以生成独立的 systemd 用户服务单元，用于监督进程崩溃后有限重启，并按现有配置重新启动 API、模型和监控。生成只写新文件，不安装、不启动，也不覆盖已有文件：

0.7.0 另提供 `oryn --config /absolute/path/budian.json service-install --start`，在具备用户 systemd 的服务器直接安装并启用新服务。部署环境、linger 和恢复边界见 [无人值守部署](unattended-service.md)。

```bash
oryn --config /absolute/path/budian.json systemd-unit --output /absolute/path/oryn.service
```

核对生成内容后，在目标服务器将其安装到用户 systemd 目录并启用。生成器记录当前 Python 可执行路径，虚拟环境被移动或删除后需重新生成。默认 API 密钥文件由服务复用；如果先前通过环境变量提供自定义密钥，请用 `--environment-file /absolute/path/private.env` 提供已有的 systemd EnvironmentFile，文件内容不会被复制进单元。保护该文件权限；默认用户服务通常需配置 linger 才能在用户未登录时随机器启动。具体行为取决于服务器 systemd 配置；服务故障快速重复发生时触发重启频率限制，不会无限高速重试。systemd 重启不会恢复中断请求的生成或重放工具调用；GPU、内存不足或模型文件缺失也不会被自动修复。

```bash
python -m pip install '.[audit,conversion]'
python -m unittest discover -s tests -v
python tools/audit.py --output docs/audit-local --upstream /path/to/pinned/vllm
python tools/build.py
```

Python 包构建不等于 CUDA 编译。kernel 测试使用合成契约，真实性能须另行测量。preflight 的 standard 模式对缺少质量凭证发出警告，verified 模式要求匹配证据；二者都不是 GPU 测量报告。

下载失败先检查仓库/commit、鉴权、网络和磁盘；未合并 LoRA 先完成 recipe；kernel 不可用先核对实际 dtype、依赖、CUDA 和目标架构。服务内容日志默认关闭，状态可用 oryn status 查看。完整限制、修复和原始检查记录见 [当前审计](review-0.3.10.md)。重复 serve 不会覆盖已运行服务的启动配置；配置不热更新，调整后需重启。

默认 [自适应准入](adaptive-serving.md) 使用有限公平队列、动态并发、token 预算和 Retry-After。可通过 `--no-adaptive-admission` 恢复静态准入。新建 vLLM 配置默认按显存拟合上下文，目标最多 264K。上面的 32768 示例使用固定长度。既有配置可通过 `--max-model-len 270336 --auto-fit-context` 开启拟合。

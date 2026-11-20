# Responses 收尾与四组烟测（0.6.2）

## SDK 收尾兼容

OpenAI 3.46.0 的 `get_final_response()` 只返回 completed，遇到合法的 incomplete 会抛 RuntimeError。本项目使用公开事件提供替代收尾方法，不 monkeypatch SDK，也不把截断伪装成 completed。已用真实 SDK、真实本地 HTTP 验证同步和异步 incomplete；错误、EOF、身份变更与清理有独立回归。

```python
import os
from openai import AsyncOpenAI
from budian.response_client import final_response_async, ResponseStreamError

client = AsyncOpenAI(api_key=os.environ["BUDIAN_API_KEY"],
                     base_url="http://127.0.0.1:8000/v1", max_retries=0)
async with client.responses.stream(model="budian", input="你好") as stream:
    response = await final_response_async(stream, timeout=300)
# 检查 response.status；incomplete 保留其原因和部分输出。
```

客户端密钥仍由用户按 SDK/本地服务设置提供；示例不含真实密钥。可以安装 `.[client]` 获得本轮测试的 SDK 3.46.0，服务器核心安装不额外依赖 SDK。

同步流使用 `final_response(stream)`，同步阻塞读取的期限由 SDK 的 HTTP timeout 控制；没有偷偷创建线程来假装实现同步总期限。异步收集默认 300 秒，关闭默认最多 5 秒（协作式取消）。方法始终关闭所接管的流，不重发请求、不执行工具、不全局保存内容。SDK/HTTP 原始异常继续传播；Responses error/failed 或没有终止事件抛 `ResponseStreamError`。异常包含固定 `code`，可用 `api_code` 读取流错误码，失败/不接受的 incomplete 可通过 `response` 访问原始终态。`allow_incomplete=False` 可明确拒绝部分结果。清理失败不变成成功，已有错误保留并加清理错误类型说明。

直接继续使用原 SDK 的 get_final_response 仍有其上游限制。此处只需替换收尾调用，不更改请求和服务端协议。客户端请求期限与安全前置分类的超时放行是两种不同机制；本轮未改安全前置行为。

## 串行四组 CUDA forward 烟测

复制 `examples/acceptance-matrix.json`，填写四组真实本地 config 和非私密 JSONL cases 路径。模板保留空值，不猜模型来源。权重标签仅 INT4/MXFP4，KV 仅显式 bfloat16/fp8；config 必须与所填 KV 一致。未知实际精度仍须检查每个 worker 的 loaded_methods 报告，标签本身不是权重格式证明。INT4 和 MXFP4 往往需要不同 GPU，逐设备分别执行适用组合；空缺或无法运行的组合须如实报告，不能把计划当成通过。NVFP4 保留兼容入口，不属于此矩阵。

可分别使用 `--weights int4` 和 `--weights mxfp4`，每次仅计划或执行该格式的两种 KV；不适用的另一格式配置可以留空。分别生成独立报告并人工汇总；单卡上的两组通过不等于四组或完整质量验收。

```bash
# 默认仅检查计划；模板未配置会明确 blocked，退出码 2。
python tools/validate_matrix.py --manifest examples/acceptance-matrix.json \
  --output-dir /tmp/oryn-matrix-plan
# 填入实际配置后，在匹配的 Linux NVIDIA/CUDA/vLLM 环境显式执行。
python tools/validate_matrix.py --manifest /path/to/matrix.json \
  --output-dir /tmp/oryn-matrix-run --execute --per-group-timeout 3600
```

使用既有 validate_gpu.py，每组独立进程、每次全新 CUDA 实例；cases 用已加载真实 tokenizer 校验模板和精确 token 数。每组超时/失败或进程组退出不能确认就停止后续组，不在污染实例上改 kernel/重试。终止宽限和强杀检查有界，输出目录必须新建，config/cases 哈希变更会阻断。已输出的原始子进程诊断继承操作者终端；不额外写用户内容日志，机器报告保留错误类型/状态。Ctrl-C 记录取消与未执行组。原生 NVFP4 checkpoint 在加载前排除；不允许在正式矩阵里加 NVFP4 或 BF16 全权重组。

GPU 烟测现在复用生产 av_cpu.environment 策略，包含默认 SM120/单步/手动关闭与实验 D2H 默认 off。仅说明请求的设置一致，真正绑定仍受原有源码哈希/架构/依赖门禁，不能由环境变量宣称 kernel 或性能通过。

四组成功也只写 `smoke_completed`，`acceptance=not_completed`，质量、吞吐、128K 质量仍为 false。视觉、needle、质量对照、32K–128K/并发性能和 MTP 实际收益仍需分别运行现有 `oryn-eval`/`oryn-bench` 与实机工具，不能把一次 forward 当作全部验收。

```bash
# 先按真实 tokenizer 准备 corpus，再针对运行中的对应服务测量。
oryn-eval --cases /path/to/public-quality-cases.jsonl --output quality.json
oryn-bench --cases /path/to/public-benchmark-cases.jsonl \
  --lengths 32768 65536 98304 130048 --output-tokens 1024 \
  --concurrency 4 8 16 32 64 --output benchmark.json
```

输入历史/模板/工具/视觉展开加输出预留合计最大 131072，且受真实模型和固定引擎能力限制。不改 RoPE、不删历史、不缩短明确输出预算，不承诺 32GB 能容纳任意并发。

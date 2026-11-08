# 可重复的交付与恢复验收

`tools/delivery.py` 只依赖 Python 3.11+ 标准库和 Git。完整源码 ZIP 与完整历史 bundle 分开保存，SHA256 通过回执/独立校验文件传递。依赖、模型、CUDA 二进制和机器环境不自动包含；恢复检查不冒充推理启动成功。

## 生成与验证

先提交需要交付的源码。浅仓库必须先取得完整历史；工具拒绝把 shallow bundle 称为完整历史。输出目录必须全新，已有交付不会被覆盖。未追踪模型、日志和凭证不打包。

```bash
python tools/delivery.py --output /tmp/oryn-package.json package \
  --output-dir /tmp/oryn-delivery

python tools/delivery.py --output /tmp/oryn-restore.json verify \
  --zip /tmp/oryn-delivery/oryn-ai-cli-0.6.1-complete.zip \
  --bundle /tmp/oryn-delivery/oryn-ai-cli-0.6.1-main.bundle \
  --work-dir /tmp/oryn-restored
```

默认恢复 bundle 的 `refs/heads/main`，并要求它与 ZIP 中的提交完全相同。可以额外指定回执中的 `--expected-commit`、`--zip-sha256`、`--bundle-sha256` 以绑定预期来源。PR/CI 检查自身未合并快照时显式 `--git-ref HEAD`；这不是 main 验收。验证失败退出非零并生成失败 JSON，保留独立目录供检查。

检查覆盖：ZIP 条目/路径/类型/重复项与体积界限、CRC/解压读取、manifest 文件大小和 SHA256、Git bundle 完整性、目标提交、Git fsck、Git 与 ZIP 全部文件一致、固定原始上游归档校验。manifest 不是签名；若来源不可信，先从可信渠道取得外部 SHA256。不要导入未核实的 benchmark baseline Python 文件。

## 验证已交付安装包

恢复 JSON 的 `source_root` 指向恢复源码。以新 venv 安装其 `delivery/0.6.1/` 中 wheel 后，用该解释器在源码目录外运行：

```bash
python /path/to/restored/source/tools/validate_installed.py \
  --project-root /path/to/restored/source --output /tmp/oryn-install.json
```

工具优先检查 `dist/`；没有该目录才查 `delivery/<当前版本>/`。也可用 `--artifact-dir` 明确指定同时含当前版本 wheel/sdist 的目录。已有 dist 缺包或错误版本时直接失败，不偷偷借另一个目录的旧包让检查通过。所有源码模块、补丁、许可证、sdist 中全部 Python 工具均核对字节。不需要手工复制 release 包到 dist。

安装 wheel 需要它声明的 FastAPI/httpx/uvicorn 依赖；源码交付不是完整离线依赖镜像。无 GPU 的安装验收不会加载真实 vLLM/CUDA/模型。CPU conversion、SDK 与扫描依赖通过 `.[audit,conversion]` 安装；真实 MLX 文本/视觉检查使用既有独立 CPU 环境。

## 故障与 CPU 对照

```bash
python tools/validate_lifecycle.py --cycles 50 --output lifecycle.json
python tools/benchmark_responses.py --baseline /trusted/previous/responses.py \
  --rounds 5 --output responses-cpu.json
```

前者为有界合成 ASGI 故障回放，检查正常响应、非 429 故障、损坏 SSE、排队/执行取消、期限、恢复与 ZDR；记录实际 wall、tracemalloc 与任务计数。后者比较完整 Python Responses 处理，输入和输出语义明确、交替执行并记录全部样本。均不证明 GPU 速度或多小时无泄漏。

用 `oryn config set responses_fragment_buffering false` 关闭分片合并优化，然后按正常流程重启。false 恢复字符串逐次累加，协议修复和大小保护继续有效。对照报告同时记录历史版本、当前开启和当前关闭三条实际执行路径；固定 ID 的回归要求开关两种事件字节完全一致。

Responses 桥接单行 SSE 与累计文本/参数分别最多 8MiB。超限返回明确 error 事件，不补 completed；上限用于异常后端保护，不能静默裁剪。桥接不提供 logprobs/其他 include 富化；显式请求会在执行前拒绝。`cache_write_tokens` 缺失时补零只用于 SDK 协议兼容，不是 KV 分配/回收统计。

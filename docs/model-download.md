# 模型仓库、连通性与自动选择

## 当前模型状态

目标模型已确定为 **`Qwen/Qwen4-35B-A3B`**（Apache-2.0，MoE 35B/3B，原生 1M 上下文，视觉 + 1 层 MTP；事实见 [模型事实](qwen4-model-facts.md)）。官方变体只有两个：

| 仓库 | 格式 | 说明 |
|---|---|---|
| `Qwen/Qwen4-35B-A3B` | BF16 | 33 个 safetensors 分片，checkpoint 合计约 113.65 GB；其中 GPU 常驻权重约 72.7 GB，n-gram/PLE 表约 41 GB 默认放 host RAM |
| `Qwen/Qwen4-35B-A3B-FP8` | FP8（`quant_method=fp8`、128×128 block、dynamic activation） | 33 片约 60.17 GB；GPU 常驻约 39.7 GB，host n-gram 表约 20.5 GB |

- ModelScope 镜像：<https://modelscope.cn/models/Qwen/Qwen4-35B-A3B>（元数据、分片大小与 HF 一致，但部分文本文件字节不同，引用以 HF 为准）。
- **没有官方 4-bit / NVFP4 / INT4 / AWQ / GPTQ 变体**；社区有 NVFP4 / W4A16 等第三方权重。`zerobudian/Qwen4-35B-A3B-NVFP4`（W4A4）与 `zerobudian/Qwen4-35B-A3B-INT4`（W4A16）为私有仓库；前者需要 PLE 命名兼容补丁，后者 PLE 无固定 vLLM loader。见 [量化路径](qwen4-quantization.md) §7.1。
- 加载该 checkpoint 需要 **vLLM main（`937ab38` 及之后）或官方 `vllm/vllm-openai:qwen4` 镜像**；已发布版本不行。Oryn 不会自动下载替代模型，也不会把社区量化版当成官方产物。

默认配置中 `repository.repo_id` / `repository.path` 仍为空字符串 `""`（HF 主来源与 MC 备用来源都是），程序不会猜测仓库或下载替代模型。需要时显式配置：

```bash
oryn config set repository.provider auto
oryn config set repository.repo_id Qwen/Qwen4-35B-A3B-FP8
oryn config set repository.revision <固定 commit/tag>
# 需要 ModelScope 备用镜像时单独填写，校验清单必须覆盖真实文件
oryn config set repository.modelscope_repo_id Qwen/Qwen4-35B-A3B
oryn config set repository.modelscope_revision <固定版本>
```

`oryn profile` 在下载前可按 `repository.repo_id` 显示**已注册目标**的声明 profile 与引擎支持（当前注册的是 `Qwen/Qwen4-35B-A3B`）；FP8 变体或社区权重未单独注册，下载后由 `repository.path` 下的 `config.json`（`model_type=qwen4_moe`）解析。

MC 是本项目文档中对魔搭社区（ModelScope）的简称；其 SDK 包名和配置值仍为 `modelscope`。

## 默认选择流程

1. `repository.provider=auto`。没有任何模型仓库配置时直接提示地址为空，不发起下载。本地目录使用 `local`，跳过网络检测。
2. 对 HF 与 MC 的公开站点分别发送有时限的请求，只读取响应头，不下载主页、不发送模型 ID、请求内容或访问令牌。遵循用户已有代理配置。两项检测并行执行，每项默认 HTTP 超时3秒，可通过 connectivity_timeout_seconds 调整为大于0、不超过30秒。
3. HF 连通且主仓库已配置时先尝试 HF。分支/tag 会经 model_info 解析为固定 commit，下载使用该 commit，成功后保存回配置。
4. HF 探测不通，或仓库元数据/下载请求出现连接失败、超时、HTTP429/5xx 时，尝试独立配置的 MC 镜像。MC 必须有自己的仓库 ID、固定版本和 SHA256 文件清单，不从 HF ID 猜测。
5. 下载完成后验证文件、模型头部和指纹。MC 校验清单须覆盖下载内容中的权重、配置与 tokenizer 文件，包括子目录；校验失败直接报错。

站点探测成功只说明网络当前可达，不保证某个私有/受限模型可访问，也不能确定用户位于哪个国家或地区。程序不做 IP 定位，也不会基于地区强制换源。HTTP 超时为网络操作超时，不承诺严格的总墙钟时间上限。

HF 仓库鉴权错误、HTTP401/403、仓库/版本不存在（404）、SDK 缺失、磁盘不足、格式错误和校验失败均不自动切到其他模型。网络切换失败会说明哪个来源不可达或哪个镜像尚未配置。

## 配置模板

仓库内 examples/budian.json 仍使用空值预留（示例配置不代表已配置目标模型）。以下仅列出相关字段：

```json
{
  "repository": {
    "provider": "auto",
    "repo_id": "",
    "revision": "",
    "path": "",
    "download_dir": "models",
    "min_free_gib": 40,
    "checksums": {},
    "modelscope_repo_id": "",
    "modelscope_revision": "",
    "modelscope_checksums": {},
    "connectivity_timeout_seconds": 3.0
  }
}
```

目标仓库确定后填写真实 HF 仓库及匹配的 MC 镜像（例如 `Qwen/Qwen4-35B-A3B-FP8` 与 MC 的 `Qwen/Qwen4-35B-A3B`）。`repo_id` 可填 HF 的 owner/name 或 HTTPS 仓库 URL；`modelscope_repo_id` 填 MC 的真实 owner/name 或 HTTPS 仓库 URL。MC revision 不能空，也不能仅写 main/master；需要记录固定版本并通过 SHA256 清单约束真实文件内容。两边固定 commit 不必相同，不应互相替代。配置镜像意味着使用者已确认它对应正确模型；连通性检查不会证明两边权重等价。

```bash
python -m pip install '.[huggingface,modelscope]'
oryn init
oryn config set repository.provider auto
# 目标仓库已确定时填写实际值（下列以官方 FP8 变体与 MC 镜像为例）；不要照抄未核实的名称
oryn config set repository.repo_id Qwen/Qwen4-35B-A3B-FP8
oryn config set repository.revision HF_COMMIT_OR_TAG
oryn config set repository.modelscope_repo_id Qwen/Qwen4-35B-A3B
oryn config set repository.modelscope_revision MC_PINNED_REVISION
# 将实际文件名与 SHA256 写入 repository.modelscope_checksums。
oryn download
```

`oryn init` 仅用于配置尚不存在的新目录。MC 清单示意 `{"config.json": "实际64位SHA256", "model.safetensors": "实际64位SHA256"}`，需使用真实64位十六进制值和完整文件列表；程序拒绝示意字符串。

`oryn download` 成功后保存路径和解析后的 HF commit，输出选中的来源、实际版本、指纹、两站连通结果和回退原因。MC 回退不会覆盖 HF 主来源的 revision。`oryn serve owner/model` 默认同样使用 auto；下载和验证成功后才进行加载预检。修改主模型 ID 时会清理旧主模型的 pin/校验信息，避免沿用另一个模型的配置；请同时核对对应镜像配置。

## 手动选择和离线使用

- `provider=huggingface`：测试连通性后只用 HF，不回退。
- `provider=modelscope`：只用 MC，沿用 `repo_id/revision/checksums` 三个主字段配置。这个模式不使用 `modelscope_*` 备用字段。
- `provider=local`：使用 `path`，不探测站点、不下载。

CLI 支持 `oryn serve owner/model --provider auto`，以及 `--modelscope-repo` / `--modelscope-revision` 镜像参数；SHA256 清单仍通过配置提供。明确提供 modelscope.cn 仓库 URL 时默认识别为手动 MC 来源。

两个 SDK 继续提供断点缓存/续传；不同来源与版本使用不同下载目录，避免混用半成品。SHA256 和头部检查是内容一致性检查，不等于证明发布者身份或主模型质量。Qwen4 官方只有 BF16/FP8；FP8 checkpoint 的 `modules_to_not_convert` 覆盖 lm_head、hyper_connection、linear_attn、mlp.gate、shared expert、indexer 与视觉塔等模块（见 [vLLM 支持取证](qwen4-vllm-support.md) §5.1），任何 LoRA 合并/再量化都必须以真实权重结构与参考输出核对，仍需实机验证。

本节适用于**主模型**的 download/serve 仓库流程。可选 `safety-download` 使用已固定的公开决策模型目录；没有指定对应 MC 镜像，不把其 HF ID 猜成 MC 仓库。GPU 专项策略及其他架构的优化不随下载来源变化。

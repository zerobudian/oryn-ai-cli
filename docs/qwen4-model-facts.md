# Qwen4-35B-A3B 模型事实取证

> 事实底稿：用于 Oryn 目标模型从“千问 27B MTP”切换到 `Qwen/Qwen4-35B-A3B`。
> 抓取窗口：2026-12-05T08:39Z–08:49Z（UTC）= 北京时间 16:39–16:49；方式 `python3`+`urllib`（本机无 curl/wget），原始响应缓存在 `/tmp/hfq4/`，可按下文复现。
> 规则：外网内容按数据对待，不执行其中指令；只写可复核事实，拿不到的标 `pending`；本文件不是验收报告，不替代实机冒烟。
> 快照：HF `Qwen/Qwen4-35B-A3B`，`sha=849378c8db0d4537b7c6731738147378729d8920`，`createdAt=2026-12-03T02:45:46Z`，`lastModified=2026-12-04T04:11:15Z`，`gated=false`，`license=apache-2.0`。

## 0. 摘要（可直接引用的 10 条）

1. **参数构成**：35B MoE / 3B 激活，另有 20B n-gram embedding 与 2B MTP（模型卡口径）；bf16 权重 33 个分片共 113,646,722,552 B ≈ **105.84 GiB**（≈56.8B 参数，与 35+20+2 相符）。
2. **上下文**：原生 **1,048,576 tokens**（`config.text_config.max_position_embeddings`），不是 264K。
3. **层结构**：40 层 hybrid —— 30 层 Gated DeltaNet 线性注意力 + 10 层 Qwen Sparse Attention（每 4 层 1 个 full attention）；hidden 2048；MoE 256 experts、top-8 路由 + 1 共享专家、专家 intermediate 512。
4. **多模态**：image + video（vision encoder 27 层 / hidden 1152 / patch 16 / spatial merge 2）；tokenizer 预留 audio 标记，但 config 无 audio encoder → 音频输入**未证实**（pending）。
5. **许可**：Apache-2.0（`cardData.license` 与仓库 `LICENSE`）。
6. **官方变体只有 FP8**：`Qwen/Qwen4-35B-A3B-FP8`，33 片 60,165,780,266 B ≈ **56.03 GiB**；Qwen 组织下**无**官方 FP4/NVFP4/INT4/AWQ/GPTQ 变体。
7. **工具/思考协议**（模板原文）：工具调用为 `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`（XML 风格，仅 `<tool_call>` 有专用边界 token）；思考块为 `<think` … `</think`；整条消息用 `<|im_start|>role` / `<|im_end|>` 包裹。
8. **官方 tokenizer 是参考实现（tiktoken）**：需 `trust_remote_code=True`、`tokenize=True`；Jinja 模板仅存在于 `tokenizer-compat/`，两套实现**token ID 可能不同**（见 §4.5 反例）。
9. **推荐采样**：thinking 模式 `temperature=1.0, top_p=0.95, top_k=20`；non-thinking 模式 `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`；默认 `reasoning_effort="high"`、`preserve_thinking=true`。
10. **与旧目标差异（仓库文档口径）**：27B 稠密 → 35B/3B MoE；264K 上下文目标 → 1M 原生；旧目标“权重尚未训练完成” → 新模型权重已发布；48GB RTX 4090 方案需重新评估（bf16 105.84 GiB、FP8 56.03 GiB 均 >48 GB）。

## 1. 采集记录

| 来源 URL | 抓取(UTC) | 结果 |
|---|---|---|
| `https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B` | 08:39:36Z | 200，4129 B |
| `.../api/models/Qwen/Qwen4-35B-A3B/tree/main?recursive=true` | 08:39:38Z | 200，10,737 B |
| `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json` | 08:39:38Z | 200，3831 B |
| `.../raw/main/README.md` | 08:39:40Z | 200，16,298 B |
| `.../raw/main/tokenizer_config.json` | 08:39:44Z | 200，7334 B |
| `.../raw/main/model.safetensors.index.json` | 08:39:46Z | 200，150,088 B |
| `.../raw/main/tokenizer-compat/chat_template.jinja` | 08:40Z 窗口 | 200，11,897 B（227 行） |
| `.../raw/main/tokenizer-compat/tokenizer_config.json` | 08:40Z 窗口 | 200，8645 B |
| `.../raw/main/generation_config.json` | 08:40Z 窗口 | 200，201 B |
| `.../raw/main/README-tokenizer.md` | 08:40Z 窗口 | 200，7431 B |
| `.../raw/main/{encoding,tokenization,processing}_qwen4.py`、`qwen4_detector.py` | 08:43Z 窗口 | 200；32,745 / 14,766 / 31,336 / 7781 B |
| `.../api/models/Qwen/Qwen4-35B-A3B-FP8`（+tree、config.json） | 08:43Z 窗口 | 200；FP8 变体 33 片 |
| HF 检索：`author=Qwen`；`-AWQ/-GPTQ/-INT4/-FP4/-NVFP4/-GGUF` | 08:43Z 窗口 | 200（见 §5.2） |
| ModelScope `models/Qwen/Qwen4-35B-A3B`、`.../repo/files` | 08:39Z 窗口 | 200（见 §5.3） |
| 模型卡基准图 `.../qwen4-35ba3b/score.png` | 08:43Z 窗口 | 200，1,953,797 B（读图转写见 §2.3） |

> 说明：根目录没有 `chat_template.jinja`（404）；Jinja 模板只在 `tokenizer-compat/` 子目录。

## 2. 模型卡事实

### 2.1 身份与元数据

| 字段 | 值 |
|---|---|
| 模型名 | `Qwen/Qwen4-35B-A3B`（HF），Qwen 组织 |
| 形态 | 多模态 MoE（image-text-to-text） |
| Weights total | 35B（3B 激活），+20B n-gram embedding +2B MTP |
| 上下文 | 1,048,576 tokens |
| 许可 | Apache-2.0 |
| 架构 tag | `qwen4_moe`；`architectures=["Qwen4MoeForConditionalGeneration"]`；`text_config.model_type="qwen4_moe_text"` |
| 处理器 | `AutoProcessor` / `AutoModelForMultimodalLM`（`transformers_info`） |
| HF 快照 | downloads 33,535 / likes 4,586（08:39Z；后续检索页显示 4,587/4,593，属快照噪声） |
| 服务名 | 官方 Qwen Cloud 上为 `qwen4-35b-a3b`（不只是 HF repo id） |

### 2.2 能力（模型卡自述）

- 长程 agentic 任务：多步任务持续交付、前端/3D/游戏等视觉与创意编码。
- token 效率：同一 effort 下 thinking 更短、每任务交互轮次更少。
- 多模态：image + video + 文本输入；video 支持按帧采样（`fps`）与 `do_sample_frames`。
- 本地/开源生态：llama.cpp、ollama、unsloth、mlx-vlm、LiteRT-LM 均有 Qwen4 支持说明（模型卡给出链接）。
- 部署入口：vLLM / SGLang / TokenSpeed 各有 Qwen4-35B-A3B recipe（模型卡给出链接）。

### 2.3 基准（`score.png` 读图转写）

> 读图转写，数值可能与原图有 ±1 位误差；引用前以原图复核。

| 基准（越大越好） | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Qwen3.8-27B | Inkling2 Mini |
|---|---|---|---|---|
| DeepSWE（Pass@1） | 61.8 | 58.7 | 42.2 | 48.2 |
| Terminal Bench 4.1 | 21.2 | 24.2 | 5.6 | 5.6 |
| NL2Repo（Pass@1） | 51.7 | 48.1 | 42.3 | 41.8 |
| Work360（pass rate） | 42.9 | 43.7 | 37.1 | 30.4 |
| APEX-Agents v1.1 | 59.0 | 61.0 | 47.5 | 50.9 |
| AutomationBench-AA | 57.9 | 55.9 | 48.2 | 41.8 |
| AA-Briefcase v1.1（Elo） | 1486 | 1567 | 1391 | 1263 |
| HealthBench | 47.4 | 34.8 | 29.8 | 45.7 |
| VideoIndex | 52.9 | 51.4 | 51.9 | 44.0 |
| ChartoGraphy | 27.8 | 24.6 | 27.8 | 22.1 |
| GPQA Diamond | 86.9 | 91.7 | 89.2 | 86.9 |
| FrontierCode-AA 2.0 | 16.1 | 27.1 | 14.9 | 15.1 |

脚注（模型卡）：Terminal Bench 4.1（Terminal-Bench）、FrontierCode-AA 2.0、AA-Briefcase v1.1、AutomationBench-AA 来自 Artificial Analysis；APEX-Agents v1.1 来自 Mercor；Work360 来自 Work360 benchmark；ChartoGraphy 用 `min_pixels = 4096*32*32`。

### 2.4 上下文、输出与多模态

- 上下文：**1,048,576 tokens** 原生。
- 输出上限（模型卡建议）：reasoning content 262,144 tokens；final response 131,072 tokens；仍在上限内留余量。
- 视觉预处理（`preprocessor_config.json`）：image `longest_edge=16,777,216` / `shortest_edge=65,536`；video `longest_edge=25,165,824` / `shortest_edge=4,096`。
- 长视频建议：把 video `longest_edge` 调到 `469,762,048`（约 224k video tokens）以获得更高帧率采样（模型卡 §Long Video Understanding）。
- 视频帧采样：vLLM 加 `--media-io-kwargs '{"video": {"num_frames": -1}}'` 后用 `extra_body.fps` 控制；默认 `fps=2`、`do_sample_frames=True`。
- 音频：tokenizer/模板预留 audio 标记，但 `config.json` 未声明 audio encoder，模型卡也未宣称音频输入 → **未证实（pending）**。

### 2.5 许可

- HF `cardData.license=apache-2.0`；仓库 `LICENSE` 为 Apache License 2.0 文本（11,544 B）。
- 无额外自定义许可文件。

### 2.6 推荐推理参数（模型卡）

| 模式 | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|---|---|---|---|---|---|---|
| Thinking（默认） | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |

`generation_config.json`：`temperature=1.0, top_k=20, top_p=0.95, do_sample=true, eos_token_id=[248046, 248044]`。

### 2.7 思考控制

- 默认：`reasoning_effort="high"`，`preserve_thinking=true`。
- 级别：`xhigh` / `high` / `low` / `off`。
- `enable_thinking=False` 等价于 `reasoning_effort="off"`；模型可能在简单任务上自行少思考。
- 模型卡提醒：多轮 agentic 任务中降低 effort 不一定减少总完成时间（可能因分析不足而返工）。

### 2.8 视频/长文建议（模型卡）

- 文本/图片推理效率优先时，发布的 `video_preprocessor_config.json` 的 `size` 偏保守；长视频需按 §2.4 调大 `longest_edge`。
- vLLM 侧实现见 PR `vllm-project/vllm#34330`；SGLang 侧见 `sgl-project/sglang#18467`（模型卡引用）。

## 3. 权重清单与几何

### 3.1 分片与总大小

- safetensors 分片：**33 个**，合计 **113,646,722,552 B ≈ 105.84 GiB ≈ 113.65 GB**（bf16，按 2 B/参数 ≈ 56.82B 参数）。
- `model.safetensors.index.json` 的 `metadata.total_size=113,646,523,896`（只计张量数据，与整文件差 198,656 B，是 33 个文件头/对齐开销）。
- 全仓库 55 个文件，合计 113,675,734,287 B；其中非分片文件 29,011,735 B。

### 3.2 关键文件

| 文件 | 字节 | 说明 |
|---|---|---|
| `config.json` | 3,831 | 架构与几何声明（sha256 `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`） |
| `model.safetensors.index.json` | 150,088 | 1,466 个权重名 → 分片映射 |
| `tokenizer_config.json`（根） | 7,334 | 参考 tokenizer（tiktoken 实现），无内嵌 chat_template |
| `tokenizer-compat/tokenizer_config.json` | 8,645 | HF tokenizers 兼容实现，含 `response_template` |
| `tokenizer-compat/chat_template.jinja` | 11,897 | Jinja 兼容模板（仅此一份；根目录无） |
| `tokenizer.json` | 13,305,274 | 兼容实现 tokenizer |
| `vocab.json` / `merges.txt` | 6,970,804 / 3,600,846 | 兼容实现词表 |
| `tiktoken.model` | 4,827,458 | 参考实现 BPE 词表 |
| `encoding_qwen4.py` / `tokenization_qwen4.py` | 32,745 / 14,766 | 参考实现（`trust_remote_code`） |
| `processing_qwen4.py` | 31,336 | 处理器；**不接受** `chat_template` 参数 |
| `qwen4_detector.py` | 7,781 | SGLang 用 tool-call detector |
| `README-tokenizer.md` | 7,431 | 参考 tokenizer 使用说明（含协议与反例） |
| `preprocessor_config.json` / `video_preprocessor_config.json` | 476 / 471 | 图像/视频尺寸参数 |
| `processor_config.json` / `configuration.json` | 132 / 29 | `{"task":"image-text-to-text"}` |
| `LICENSE` | 11,544 | Apache-2.0 |

### 3.3 特殊 token（`tokenizer_config.json` 的 `added_tokens_decoder`，共 33 项，248044–248076）

| 内容 | ID | 内容 | ID |
|---|---|---|---|
| `<|endoftext|>` | 248044 | `<|im_start|>` | 248045 |
| `<|im_end|>` | 248046 | `<|vision_start|>` | 248053 |
| `<|vision_end|>` | 248054 | `<|vision_pad|>` | 248055 |
| `<|image_pad|>` | 248056 | `<|video_pad|>` | 248057 |
| `<tool_call>` | 248058 | `</tool_call>` | 248059 |
| `<tool_response>` | 248066 | `</tool_response>` | 248067 |
| `<think` | 248068 | `</think` | 248069 |
| `<|audio_start|>` | 248070 | `<|audio_end|>` | 248071 |

config 交叉印证：`image_token_id=248056`、`video_token_id=248057`、`vision_start_token_id=248053`、`vision_end_token_id=248054`、`text_config.bos_token_id=eos_token_id=248044`；`generation_config.eos_token_id=[248046,248044]`。

### 3.4 `config.json` 关键字段（`text_config`，原文）

```
hidden_size 2048, num_hidden_layers 40, num_attention_heads 16, num_key_value_heads 2,
head_dim 256, max_position_embeddings 1048576, vocab_size 248320, tie_word_embeddings false,
layer_types: 40 项（30 linear_attention + 10 full_attention，每 4 层 1 个 full）,
num_experts 256, num_experts_per_tok 8, moe_intermediate_size 512,
shared_expert_intermediate_size 512, hidden_act silu, rms_norm_eps 1e-6,
mtp_num_hidden_layers 1, mtp: {hybrid: true, layer_types: [full_attention], num_hidden_layers: 1},
rope_theta 10000000, partial_rotary_factor 0.25,
rope_parameters: {mrope_interleaved: true, mrope_section: [11,11,10], rope_type: default},
linear_attention: {linear_num_key_heads 16, linear_num_value_heads 32,
  linear_key_head_dim 128, linear_value_head_dim 128, linear_conv_kernel_dim 4,
  mamba_ssm_dtype float32},
sparse indexer: {indexer_n_heads 4, indexer_kv_heads 1, indexer_head_dim 128,
  indexer_compress_ratio 4, indexer_budget 2048},
n-gram: {ngram_size 3, ngram_vocab_size_base 10000000, split_ngram_parts 128,
  heads_per_ngram 8, make_ngram_vocab_size_divisible_by 512, ple_layer_ids [2], ple_embed_dim 2048},
vision_config: {depth 27, hidden_size 1152, intermediate_size 4304, num_heads 16,
  patch_size 16, temporal_patch_size 2, spatial_merge_size 2,
  out_hidden_size 2048, num_position_embeddings 2304, model_type qwen4_moe_vision}
```

> 参数构成交叉核对：10,000,000 × 2,048 ≈ 20.48B（n-gram 表）+ 35B（LM）+ 2B（MTP）≈ 57B，与 bf16 权重反推的 ≈56.8B 参数一致（推断，非官方声明）。

### 3.5 KV 几何（按声明字段推算，非实测）

- 只有 **10 层 full_attention** 持有随上下文增长的 KV；30 层线性注意力（Gated DeltaNet）是每序列固定大小状态，不随 token 线性增长（具体布局以引擎实现为准）。
- KV per token per sequence = 2（K,V）× 10 层 × 2 KV heads × 256 head_dim × dtype 字节：
  - bf16：**20,480 B/token ≈ 20 KiB**（若 MTP 层 KV 也缓存，+1 层 → 22,528 B/token）。
  - 1,048,576 tokens → ≈ **20.0 GiB**（10 层 bf16）。
  - 270,336 tokens（仓库旧目标 264K）→ ≈ 5.16 GiB；262,144 → 5.0 GiB。
- 另有稀疏注意力 indexer 缓存（`indexer_kv_heads=1`、`indexer_head_dim=128`、`indexer_compress_ratio=4`），vLLM recipe 默认 `indexer_kv_dtype=fp8`；其精确布局以引擎为准（pending）。
- 免责：以上为声明字段算术，不含 block/page 对齐、线性注意力状态、视觉 token 与 MTP 缓存细节。

## 4. chat template 与 Agent 协议（Oryn 选 parser 的直接依据）

### 4.1 两套实现（事实）

1. **参考实现（官方推荐）**：`encoding_qwen4.py` / `tokenization_qwen4.py`，tiktoken 实现；`tokenizer_config.json` 声明 `AutoTokenizer`，用法要求 `trust_remote_code=True`、`tokenize=True`；控制 token 在 **ID 级**独立（`<think`=248068、`</think`=248069、`<tool_call>`=248058 等），普通文本里的 `<`/`think` 不会拼成控制 token。
2. **Jinja 兼容实现**：仅 `tokenizer-compat/` 子目录（`tokenizers` 后端 + `chat_template.jinja`）；用于需要 Jinja 模板的生态（HF/vLLM/SGLang 等）。`README-tokenizer.md` 明确说明它是兼容路径，**分词结果可能与参考实现不同**。
3. **处理器拒绝 Jinja**：`processing_qwen4.py` 的 `apply_chat_template` 文档写明 “Qwen4 has no Jinja template”，传入 `chat_template` 会报错；应直接调用 `Qwen4Tokenizer.apply_chat_template` 或 `processor.apply_chat_template(messages, tools=...)`。

### 4.2 Jinja 模板原文片段（`tokenizer-compat/chat_template.jinja`）

工具说明（L56 起）：

```jinja
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
...
```

工具调用格式（L69–70 与 L81–91）：

```jinja
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>
```

```jinja
'<tool_call>\n<function=' + tool_call.name + '>\n'
# 每个参数：
'<parameter=' + arg + '>\n' + value + '\n</parameter>\n'
'</function>\n</tool_call>'
```

系统与思考（L120、L199–212、L221–227）：

```jinja
# 无用户 system 时的系统行
'<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.'

# assistant（每条历史 assistant 恰好一个紧凑 think 块）
'<|im_start|>assistant\n<think' + reasoning + '</think' + content + tool_calls + '<|im_end|>'

# 生成提示
'<|im_start|>assistant\n' + '<think'      # reasoning_effort != off
# reasoning_effort == off 时，紧接预填 '</think'
```

工具结果（L216）：

```jinja
'<|im_start|>tool\n' + content + '\n<|im_end|>\n'
```

其它角色（L187）：

```jinja
'<|im_start|>' + role + '\n' + content + '<|im_end|>\n'
```

### 4.3 参考编码器常量与解析 API（`encoding_qwen4.py`）

| 常量/行为 | 值/位置 | 说明 |
|---|---|---|
| 消息包裹 | `<|im_start|>role\n` … `<|im_end|>\n` | 与 Jinja 一致 |
| 工具调用 | `<tool_call>` / `</tool_call>` | 仅外层有专用 token；`<function=…>`/`<parameter=…>` 是普通文本 |
| 工具响应 | `<tool_response>` / `</tool_response>` | **声明但不再渲染**（“no longer in use”）；工具结果走 `role="tool"` 消息 |
| 思考 | `<think` / `</think` | 控制 token 248068/248069 |
| 系统渲染 | `_render_system`（L369–380） | 只渲染给定 system 内容 + 可选 tools 块；`encode()` 负责 adaptive reasoning system 插入（L43） |
| 工具结果渲染 | `_render_tool`（L387–391） | `tool\n` + content + `\n<|im_end|>`；**不渲染 tool_call_id，不包 `<tool_response>`** |
| 解析 API | `parse_assistant_response_ids` | 以控制 token ID 为边界；未闭合 `<think`/`<tool_call>` 直接报错，不做猜测 |
| 流式 | `Qwen4StreamingResponseParser` | 需 `skip_special_tokens=False`；与 `transformers` 内置 `Qwen4StreamingResponseParser` 对齐 |

### 4.4 兼容实现的 `response_template`（`tokenizer-compat/tokenizer_config.json`）

```json
{"defaults": {"role": "assistant"},
 "start_anchor": "<|im_start|>assistant\n",
 "fields": {
   "reasoning_content": {"open": "<think>", "close": "</think>", "content": "text"},
   "tool_calls": {"open_pattern": "<tool_call>\\r?\\n<function=(?P<name>.*?)>",
                  "close": "</tool_call>", "repeats": true, "content": "xml-inline",
                  "content_args": {"tag_pattern": "<parameter=(?P<key>.*?)>\\r?\\n(?P<value>.*?)\\r?\\n</parameter>",
                                   "value_parser": {"name": "text", "args": {"strip": false}}},
                  "transform": {"type": "function",
                                "function": {"name": "{name}", "arguments": "{content}"}}},
   "content": {"close_pattern": "<\\|im_end\\|>\\s*", "content": "text"}}}
```

含义：解析器可以按文本/正则抓 `<tool_call>` 块；参数值按**文本**保留（`strip=false`），`arguments` 是 `<parameter>` 拼出的 XML 片段，不是 JSON。

### 4.5 对 Oryn 选择 parser 的事实性含义

- **工具调用**：模型输出的是 XML 风格 `<tool_call><function=…><parameter=…>`；官方 vLLM recipe 为 Qwen4 指定 `--tool-call-parser qwen4`、`--reasoning-parser qwen4`（见 §5.4 / vLLM recipe）。因此“给 Agent 用的 XML 解析器”= **vLLM 的 `qwen4` 工具解析器**（不是通用 XML 库，也不是旧 `qwen3_coder`）。
- **思考**：`<think`…`</think`（无 `thinking`）；生成提示会预填 `<think`，`reasoning_effort=off` 时预填 `</think`，解析器必须处理这两种开头。
- **token ID 陷阱**：参考实现里用户字面量 `<think` 是 3 个普通 token（`<` / `think` / `>`，README-tokenizer 示例为 361/26003/29）；按 Jinja 兼容模板重分词可能得到 `<th` / `ink` / `>`（示例 13314/741/29）。**能拿到参考 tokenizer 时应按 ID 解析**（`parse_assistant_response_ids`）；只能拿 Jinja 模板时按文本标记解析，且不能依赖 token ID 一致性。
- **工具结果**：没有 `<tool_response>` 包裹，`tool_call_id` 不渲染；若客户端需要关联 ID，只能由服务端/Agent 侧维护（事实陈述，是否影响 Oryn 由实现方判断）。

## 5. 量化变体与镜像

### 5.1 官方变体

| 仓库 | 大小 | 量化 | 备注 |
|---|---|---|---|
| `Qwen/Qwen4-35B-A3B`（本模型） | 33 片 113,646,722,552 B ≈105.84 GiB | bf16（无 `quantization_config`） | 基线 |
| `Qwen/Qwen4-35B-A3B-FP8` | 33 片 60,165,780,266 B ≈56.03 GiB | `quant_method=fp8`，`weight_block_size=[128,128]`，`activation_scheme=dynamic`；`modules_to_not_convert` 含 `lm_head`、`embed_tokens`、hyper-connection mixer、`mlp.gate`、`shared_expert`、linear_attn 内部层等 | 官方唯一量化变体 |

- Qwen 组织下检索 `author=Qwen&search=Qwen4` 仅 2 个结果（本模型 + FP8）→ **无官方 FP4/NVFP4/INT4/AWQ/GPTQ**。

### 5.2 社区变体（HF 检索计数，2026-12-05 快照，仅列存量不代表质量）

| 检索词 | 命中数 | 代表 |
|---|---|---|
| `Qwen4-35B-A3B-GGUF` | 100（上限） | unsloth（约 358 万下载）、ggml-org（97.3 万）等 |
| `Qwen4-35B-A3B-NVFP4` | 65 | RadixArk、local-inference-lab、dealignai、Shockem/kaushikvira 等 |
| `Qwen4-35B-A3B-INT4` | 13 | 含 litert-community LiteRT-LM |
| `Qwen4-35B-A3B-GPTQ` | 9 | 社区 GPTQ 变体 |
| `Qwen4-35B-A3B-AWQ` | 1 | HDCharles…NVFP4-awq |
| `Qwen4-35B-A3B-FP4` | 1 | GGUF 命名变体 |
| MLX（oQ*/4bit/8bit） | 见 mlx-community（oQ4e-mtp / oQ6e-mtp / oQ8e-mtp / 4bit / 8bit / bf16） | mlx-community |
| EXL3 | 见 turboderp | 社区 |

### 5.3 ModelScope 镜像

- 存在：`https://modelscope.cn/models/Qwen/Qwen4-35B-A3B`，Id `1657774`，由 `FromSite=maas` 导入。
- 元数据：created `2026-12-03T02:27:32Z`，storage 113,675,731,750 B，downloads 10,001，stars 158，license apache-2.0，`ModelType=["qwen4_moe"]`，`SupportInference="txt2txt"`（镜像自述，未区分多模态）。
- 文件：51 个 tree 条目 / 50 个 blob（未展开 `tokenizer-compat/` 子目录）；33 个分片大小与 HF 一致；6 个文本文件大小不同（`.gitattributes` 2280 vs 2348、`LICENSE` 11343 vs 11544、`README-tokenizer.md` 7215 vs 7431 等）→ 文本文件与 HF 不完全一致，引用以 HF 为准。

### 5.4 vLLM 官方 recipe 默认命令（新目标“默认挂载项”的事实来源）

来源：`https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B`（08:56Z 抓取）：

```bash
export VLLM_USE_RUST_FRONTEND=1
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len auto \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

> 注：上述 `--disable-flashinfer-autotune` 是 recipe 原文，固定快照可直接接受：argparse 注册的是
> `--enable-flashinfer-autotune`，`FlexibleArgumentParser` 的 `EnableDisableAction` 把 `--enable-`
> 反义映射为 `--disable-`（`--no-enable-flashinfer-autotune` 也仍兼容）。Oryn 原样传该 flag，
> 见 `vllm-upgrade-diff.md` §6.4 的静态审计。

- 原生 NVFP4 KV cache（recipe 称约为 BF16 K/V 的 1/3.6），QSA indexer 缓存用 FP8。
- 硬件（recipe）：单卡 H200 或数据中心 Blackwell（B200/B300/GB200/GB300）、单卡 MI350X/MI355X 或双核 PPU；**H100 与 DGX Spark 可跑 FP8**；FP8 权重常驻显存 39.7 GB，N-gram 表默认 offload 到主机内存（FP8 20.5 GB / BF16 41 GB）。
- 注意：以上是上游 recipe 默认，Oryn 是否/如何采纳需另行验证（版本、flag 名、与 Oryn 中间件的兼容性）。

## 6. 与旧目标“千问 27B MTP”的差异

旧口径来自本仓库文档（`README.md:13`、`docs/next-phase-roadmap.md:1,5,20,21,32,64,73`、`docs/gpu-5090-acceptance-2026-11-22.md:29-30`）；新口径来自本文件。旧模型的准确身份/仓库/许可仍为 `pending`，下表“旧”列只引用仓库现有表述。

| 维度 | 旧目标（仓库文档口径） | 新目标 Qwen4-35B-A3B |
|---|---|---|
| 身份/仓库 | “千问 27B MTP”，准确名称、repo、revision、许可待定；权重“尚未训练完成” | `Qwen/Qwen4-35B-A3B`，Apache-2.0，权重已发布，sha `849378c8…8920` |
| 规模 | 27B 稠密 | 35B MoE / 3B 激活（+20B n-gram +2B MTP） |
| 层结构 | `Qwen3_5ForConditionalGeneration`，64 层 hybrid（每 4 层 1 个 full attention），MTP 1 层，含视觉编码器 | `Qwen4MoeForConditionalGeneration`，40 层 hybrid（30 linear + 10 sparse full），MTP 1 层（hybrid），视觉编码器 27 层 |
| 注意力 | Qwen3.5 混合（线性 + 全注意力） | Gated DeltaNet 线性 + Qwen Sparse Attention（3:1），带 indexer |
| 上下文 | 目标 264K（仓库上下文上限 264×1024） | 原生 1,048,576（是旧目标的约 4 倍） |
| KV 几何 | 旧目标未在本仓库给出精确几何（pending） | 10 层 × 2 KV heads × 256 dim；bf16 20 KiB/token；可配合 native NVFP4 KV（recipe） |
| 视觉 | 有视觉编码器 | image+video；vision 27 层 / hidden 1152 / patch 16 |
| 量化 | 计划 FP4/INT4 权重；KV 仅 BF16/FP8 | 官方 bf16 与 FP8；社区 NVFP4/INT4/AWQ/GPTQ/GGUF/MLX 已有；原生 NVFP4 KV + FP8 indexer（recipe） |
| 硬件基线 | 48GB 改装 RTX 4090，32 并发主档 / 48 扩展档 | 原版 bf16 105.84 GiB、FP8 56.03 GiB 均 **>48GB**；recipe 基线是 H200/B200/B300 等，H100/DGX Spark 可跑 FP8；48GB 单卡需另找量化权重（未验证） |
| 许可 | 待定 | Apache-2.0 |

**直接推论**：若正式切换，仓库里“27B 稠密 INT4 + 48GB 4090 + 264K 上下文 + FP8/ BF16 KV”的验收假设不能直接复用；需要按 MoE、1M 上下文、NVFP4 KV、视觉与官方 FP8/权重体积重新写验收矩阵。

## 7. 待确认（pending）

1. 旧目标“千问 27B MTP”的准确 repo / revision / 许可 / 权重状态（本文件旧列均按仓库文档转述）。
2. 音频输入是否支持（tokenizer/模板有 audio 标记，config 无 audio encoder，模型卡未宣称）。
3. 线性注意力（Gated DeltaNet）每序列状态的精确布局与显存占用（引擎实现相关）。
4. indexer 缓存的实际大小与作用机制（只有声明字段，未见引擎侧文档）。
5. 1M 上下文在 48GB 级单卡上的实际可服务长度（依赖引擎、量化与 KV 量化；需实测）。
6. vLLM 版本与 Oryn 目标 flag/解析器名的兼容矩阵（`--attention-config.*` 形式是否稳定、`--max-model-len auto` 的最小版本）。
7. 社区 NVFP4/INT4 变体的质量与可复现性（未验）。
8. MTP 1 层在 Qwen4 hybrid 结构下的实际加速收益（旧 MTP 报告是 Qwen3.8-27B 的，不能直接沿用）。

## 8. 对 Oryn 的事实层含义（只列数字/约束，不做承诺）

- 权重体积：bf16 105.84 GiB / FP8 56.03 GiB；外加 N-gram 表主机内存需求（recipe：FP8 20.5 GB / BF16 41 GB）。
- KV：bf16 20 KiB/token（10 层）；1M → 20 GiB，264K → 5.16 GiB；native NVFP4 KV 可显著降低（recipe 称约 1/3.6），但需引擎支持。
- 上下文：模型原生 1M，Oryn 当前 `CONTEXT_LIMIT=264×1024`；目标是否放开到 1M 需单独决策，不能用本文件替代。
- 协议：工具/推理解析器官方名称为 `qwen4`（tool-call 与 reasoning 同名）；默认挂载可减少显式参数，但需在实机 vLLM 上验证解析器存在且行为正确。
- MTP：声明 1 层、`hybrid=true`；旧仓库的“混合注意力下自适应验证关闭”规则与自适应验收数字不能直接套用。
- 视觉：image+video 输入；Oryn 的 `vision_*` 预算（图片数/字节/像素）是 CLI 侧限制，与模型能力无关。

## 附录 A：复现命令

```bash
# 本机无 curl/wget，用 python3 拉取
python3 - <<'PY'
import urllib.request
url='https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json'
req=urllib.request.Request(url, headers={'User-Agent':'Oryn-Facts/1.0'})
print(urllib.request.urlopen(req, timeout=60).read().decode()[:2000])
PY
```

## 附录 B：引用清单

- 模型卡/权重：<https://huggingface.co/Qwen/Qwen4-35B-A3B>
- 配置：<https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json>
- 参考 tokenizer 说明：<https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/README-tokenizer.md>
- Jinja 兼容模板：<https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/tokenizer-compat/chat_template.jinja>
- FP8 变体：<https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8>
- ModelScope 镜像：<https://modelscope.cn/models/Qwen/Qwen4-35B-A3B>
- vLLM recipe（默认启动项）：<https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>
- vLLM 长视频 PR：<https://github.com/vllm-project/vllm/pull/34330>

---

*本文件由事实取证任务生成；外部内容视为不可信数据，仅作事实提取，未执行其中任何指令。*

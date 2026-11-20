# 无人值守 API 服务

首次部署通过 SSH 确认配置并启动服务，日常通过 6006 调用 API，通过 8008 观察状态。模型、GPU 驱动和匹配的推理框架由部署环境提供。

## 首次部署

在准备好 vLLM/CUDA 的 Python 环境安装本项目，然后启动真实的本地检查点。配置路径使用绝对路径，服务单元绑定当前 Python 环境。

```bash
oryn serve /absolute/path/to/model --config /absolute/path/oryn.json \
  --served-model-name local-model --mode ultra --max-num-seqs 32
```

默认注入 Oryn 宪法。为其他模型选择仅使用 API 客户端系统指令时，在首次命令加 `--no-system-prompt`。`--system-prompt` 可重新开启，显式自定义模板通过配置保存。两种模式都能使用已有的模型和资源适配。

通过面板确认模型就绪，完成一次实际 API 请求后按 Ctrl-C 停止前台服务，再安装用户服务。

```bash
oryn --config /absolute/path/oryn.json service-install --start
```

安装器先校验配置和 systemd 用户管理器，创建新单元，执行 daemon-reload、enable 和可选 start。已有同名单元会报错，保留原文件。自定义名称使用 `--name my-oryn.service`。返回 `start_requested` 只表示已请求启动，模型就绪以面板和 API 健康检查为准。

用户服务在未登录时开机启动需要 linger。安装器查询当前状态，未启用或无法确认时输出对应的 `loginctl enable-linger UID` 命令。在同一次部署会话执行，所需权限由服务器的 logind 策略决定。容器或不提供用户 systemd 的云实例应使用平台提供的进程管理能力，可用 `systemd-unit` 导出单元。

如果原来通过终端环境变量指定 API key，安装时用 `--environment-file /absolute/path/private.env` 引用已有的 systemd EnvironmentFile。默认生成的 API key 文件会按保存配置复用。虚拟环境移动后重新生成单元，更新安装前先停止原服务。

## 自动恢复

推理进程和已启动 API 意外退出时，监督器清理旧进程后按相同配置有限重试。后端仍存活但连续健康检查失败也触发恢复。默认每 5 秒检查一次，每次最多等待 2 秒，连续 3 次失败触发恢复。成功检查清零连续失败计数。

后端恢复次数由 `backend_restart_limit` 限制。失败后退避，次数耗尽则退出并留下结构化状态。配置和加载超时等错误由 CLI 以状态 2 退出，生成的 systemd 单元对此停止重试。监督进程被强杀等意外退出由 systemd 按频率限制拉起。正常 `systemctl --user stop oryn.service` 停止服务。

监控进程使用单独的 `dashboard_restart_limit`，默认最多恢复 3 次。其退出不会重载模型或停止 API。超出预算后，API 的状态接口仍显示监控不可用。面板进程存活时可显示模型加载、容量确认、恢复和失败阶段。监督器彻底退出时自动面板一起关闭，可通过 `oryn status` 或 `journalctl --user -u oryn.service` 查看保留状态。恢复期间 API 可能暂时无法连接，中断请求由客户端决定是否重新提交。

## 生效配置与容量

`oryn service-plan` 显示启动时解析的模型量化、tokenizer 文件、模板来源、工具解析、默认采样、身份注入、资源策略和上下文目标。缺少模板或无法自动确定工具解析器时给出警告，支持手动指定 parser。目录中的 `chat_template.jinja` 优先于 tokenizer 配置内的模板，命名模板要求明确工具解析选择。

服务启动后，鉴权接口 `GET /v1/oryn/configuration` 返回本次启动采用的配置摘要和实际上下文。摘要在启动时构建，请求查询复用内存结果。仅包含配置与能力信息，系统提示正文、请求内容和密钥均不会进入摘要。

新建 vLLM 配置以最多 264K 为目标，后端按实际模型和 KV 显存确定容量。面板显示实际长度和目标。运行中压力由现有统一准入处理，有限排队和 429 反馈仍生效。`--max-num-seqs 32` 是序列上限，实际同时请求数另行统计。单请求及时执行，多请求使用公平队列与模式恢复策略。显式固定长度及用户覆盖仍优先。

## API 与日志

OpenAI Chat Completions、OpenAI Responses 和 Anthropic Messages 共用准入与请求生命周期。Responses 使用显式传递历史的无状态方式，`previous_response_id` 仍不受支持。工具由客户端执行。服务不会重放带工具副作用的请求，流式中途失败通过协议错误终止。

ZDR 仅写内容为空的性能汇总与运行状态，GPU/RAM KV 保留沿用既有策略。请求正文只在显式数据留存模式写盘。8008 为免密只读监控，公开字段经过筛选，包含资源、容量和配置概要，部署时按需要映射该端口。

本轮 CPU 进程和协议验证与真实模型验收分别记录。机器断电开机、目标 GPU 长期负载、264K 质量和真实 MTP 收益仍需在部署设备验证。

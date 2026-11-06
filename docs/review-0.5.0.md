# 图片专项与代码审查（0.5.0）

基线 main `ab03c75f55f0d9eaf5770f3da6218c59daa7f9a6`。先以 `e6570c8` 提交 [计划](vision-optimization-plan.md)。本轮补齐 Apple MLX-VLM 图片后端，优化可核验的输入与预处理工作量，并复查完整软件回归。

实现：实际本地 VLM/processor/视觉权重加载；保留 user 图文和历史图片顺序；请求内重复图解码复用；单次 processor 结果用于上下文与生成；视觉模块/模板契约检查；ZDR 无跨请求图片、特征或 KV 缓存；私有 reset 接口、取消/内存/清理保护。NVIDIA 继续原 vLLM 视觉路径，仅共享分块 Base64/HMAC、字节/数量门禁和显式图片预算；其他架构 kernel 与量化/LoRA 数学保持原样。

审查修复了四处具体问题：

1. MLX-VLM 的 model_file 可执行 checkpoint Python，普通 trust_remote_code 参数不足以覆盖；本项目在预检、探测和加载前明确禁止。
2. 严格 HF image processor 不接受被误传的文本 padding 参数；使用每实例、依声明过滤的适配，不全局改 Transformers。
3. 图片模式缺少内部 reset 路由会使网关清理后持续阻断；补上鉴权路由并拒绝提前确认清理。
4. 断连探测可能吞掉任务取消，流式交接会等到生成结束，有限队列可能卡住；新增停止信号和超过队列容量的回归。模型异常的 5xx 错误类型也修正为 server_error。

另外在调用 PNG/JPEG/WebP codec 前读取尺寸，超出单图或整请求剩余像素预算先拒绝，避免先分配下一张大图再判断。模型加载前刷新可用统一内存预算，纳入其他启动组件已占用的内存；不把检查说成对外部抢占/原生 OOM 的硬保证。

CPU 回归、请求 1,200 组边界、12 项上游接口、AV/缓存 CPU 检查、静态扫描与包安装证据保存在 [audit-0.5.0](audit-0.5.0/summary.json)。[真实库视觉 CPU 烟测](audit-0.5.0/vlm-cpu.json) 实际运行随机 tiny Llava；[Base64 测量](audit-0.5.0/vision-validation-benchmark.json) 只量校验临时 Python 分配，不是整机或推理基准。原始告警保留并人工处置，没有屏蔽扫描来制造零告警。

没有目标 NVIDIA、Apple Silicon、nvcc 或私有主模型。未验证 Metal/CUDA 视觉 kernel、Oryn 实际图像理解、LoRA/MTP 质量、最大 128K、四组真实权重/KV 和 GPU 吞吐。NVFP4 范围不变；实验 MTP 补丁仍默认关闭。当前 standard 模式明确 unverified，不升级为硬件验收通过。

使用、优化依据和限制见 [图片说明](vision-optimization.md)。本轮 Python 包和源码可交付；实际硬件与模型验收仍独立待办。

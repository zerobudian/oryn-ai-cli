# 0.6.2 剩余项处理与审查

基线 main `9e6af4bc89977666ccb6ef08a0db5fbcb6d38002`。先提交计划 `72b6555`，保存本地标签与修改前完整历史 Drive 备份。处置清单见 [R01–R06](remaining-closure-0.6.2.md)。本轮解决可编码和复现的剩余项，外部 SDK 原调用和硬件/模型质量边界不能用改名伪装消失。

## 完成的软件与核验

- 使用公开事件的 `final_response` / `final_response_async`，正确收取 completed 和 incomplete；failed/error/缺失终态/身份变更明确失败，关闭流。异步有消费期限和协作式关闭期限，同步读期限由 SDK HTTP timeout 控制。不使用 SDK 私有状态、不 monkeypatch、不自动重试；真实 SDK 同步 HTTP、异步高层和 raw 流有回归。原 SDK get_final_response 自身未被修改，使用说明明确替换最后的收尾调用。
- 收尾器的参数校验纳入 finalizer，调用方已打开流时，即使传入非法消费/关闭期限或模式参数也会关闭；关闭预算无效时用安全默认值，已有错误保留。此边界是在最终关闭路径复审中发现并修复，未进入 main 后再掩盖。
- GPU 烟测补上生产使用的 ORYN_AV_CPU_COST_OPTIMIZATION 策略，复用 av_cpu.environment。CPU 回归验证 SM120/单步配置为 1，其他架构/关闭配置为 0，实验 D2H 仍为 0；不把环境变量当 GPU 加速证据。
- 四组协调器仅允许 FP8/MXFP4 × 显式 BF16/FP8 KV。空模型/配置/语料模板明确 blocked。串行独立进程、输入哈希固定、首失败/超时/清理未确认停止；真实 CPU 进程超时和中断/未执行状态有测试。权重格式标签不冒充加载格式证明；全成功也只标 smoke_completed，quality/throughput/128K quality 仍为 false。NVFP4 不执行正式矩阵。
- 经 Drive 连接器重新取回 0.6.1 ZIP 和 bundle，实际下载原始字节并重算 SHA256，均匹配旧回执；从云端下载件恢复出 452 文件、相同 main 和完整 Git 图，fsck 与三份原始上游归档通过。一个短效文件引用过期返回 403 后刷新授权引用完成，没有绕过权限；引用凭证不进入源码或交付报告。旧回执不回写成当时已做，新证据独立保存；0.6.2 最终云端制品另行绑定新回执。

## 验证

严格完整 CPU 回归 **289 项，零失败、零错误、零跳过**；Ruff F/E9、字节码、1,200 组边界、15 项固定上游契约、上游 AV/缓存 CPU 数学检查通过。Bandit 无 HIGH，LOW/MEDIUM 保留并依 [告警处置](audit.md) 复核，不用 nosec 隐藏。新收尾器的取消/超时/清理失败、缺终态/终态之后错误和状态一致性均有回归；不由有限测试宣称没有未知缺陷。

真实库随机 tiny 文本 CPU 5 项、视觉 CPU 8 项通过。Python wheel/sdist 构建和仓库外安装通过 34 项检查，39 个模块与源码逐字节一致，收尾模块导入不需要 SDK。安装/源码历史恢复、PR 与 exact main CI 结果绑定原始 JSON/交付回执。同步网络读取不是独立总墙钟期限；不可取消的外部原生调用也不因 Python timeout 自动终止。真实 CUDA/Metal 故障恢复仍需对应设备。

没有改动原始 vLLM、量化/转换数学、模型来源、其他 GPU/Apple 路径和实验 kernel 默认值。主模型 URL/RepoID/path 默认仍为空，ZDR 默认与本地安全超时放行不变。新的 client 模块只按调用方意图消费当前流，无跨请求内容缓存。协调器报告不存提示词/生成文本，标准输出诊断由操作者控制；不为测试修改用户配置或在失败 CUDA 实例上回退另一个 kernel。

## 未执行项仍受前置条件阻断

观察到无 NVIDIA GPU、nvcc、CUDA PyTorch；没有 Apple Silicon/Metal 或真实 Oryn 权重。128K 质量、视觉效果、四组真实 forward/kernel 数值、MTP 收益、安全分类准确率和实际并发/吞吐仍不能被本轮 CPU 结果替代。独立 smoke 协调入口不是完整的质量/needle/视觉/并发验收器；后续实际执行仍使用真实语料、阈值与模型。没有声明 CUDA/Metal 编译执行或生产性能已通过。

# 完整上游源码归档

archives/ 中保存未修改的完整 vLLM、OpenJev 和 decider 源码 tar.gz。精确 commit、文件大小与 SHA256 见 SOURCES.json；不是只有链接或许可证摘要。可用 `tar -xzf archives/vllm-upstream.tar.gz -C /your/source/directory` 解压到单独目录（先创建目录）。

vLLM 的其他架构、显卡和平台代码均在原归档中保留。所有归档内部的原始许可证、版权头、第三方声明保持原样。完整源码保留不代表已在当前环境编译 CUDA 或验证所有 GPU。

Oryn 的适配通过顶层 budian/ 下的控制层和 vLLM 插件接入，不需要修改这些归档。Python wheel/sdist 不重复打包这些第三方归档，也不包含模型权重；安装实际依赖时仍须匹配目标驱动和 CUDA 工具链。

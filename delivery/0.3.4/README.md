# Oryn AI CLI 0.3.4 构建产物

包含 wheel、Python 源码分发包与 SHA256SUMS.txt。Linux 下在此目录执行 `sha256sum -c SHA256SUMS.txt` 校验。

安装 wheel 前先准备适合实际 GPU 的 CUDA PyTorch/vLLM。旧 budian-ai 分发应先卸载，再安装 oryn-ai-cli 分发，避免共享文件冲突。安装后使用 oryn；旧 budian 命令仍保留。完整 Git 历史通过克隆本仓库获取，第三方完整源码位于 ../../upstream/archives/。

这只是 Python 包构建和 CPU 检查，不包含 CUDA 原生编译或性能验收。当前回归84项通过，已知限制见 ../../docs/review-0.3.2.md。

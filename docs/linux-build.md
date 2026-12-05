# Linux 构建与安装验证

Oryn 自有代码是 Python 控制层和 vLLM 插件。Linux 上构建的 `py3-none-any.whl` 不含 CUDA 二进制，也不是独立可执行文件；运行推理仍需要匹配的 CUDA/PyTorch/vLLM、实际模型和相应 Kernel。

## 当前验证

Linux x86_64、Python 3.12.14 环境重新构建 wheel/sdist，并在仓库外使用已安装的发行包执行 23 项检查：版本、27 个模块逐字节比对、CLI/旧命令、空模型配置、错误处理、私有缓存鉴权、插件注册、许可证和依赖元数据均通过。依赖使用已有 CPU 环境，没有据此声称 CUDA 或主模型验证。

原始结果见 [linux-install.json](linux-build/linux-install.json)。GitHub CPU CI 新增独立 venv 安装及仓库外检查，避免仅从 checkout 测试造成安装包缺失被掩盖。该 venv 共享 CI 已安装的依赖，隔离本项目安装位置；不是全新解析一套 CUDA 依赖。

```bash
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
python -c "import setuptools.build_meta as b; b.build_sdist('dist')"
# 在另一个依赖已就绪的环境安装 wheel，然后从仓库外验证
python -m pip install --no-deps /absolute/path/to/dist/oryn_ai_cli-0.3.9-py3-none-any.whl
cd /tmp
python /absolute/path/to/oryn-ai-cli/tools/validate_installed.py \
  --project-root /absolute/path/to/oryn-ai-cli --output /tmp/oryn-linux-install.json
```

## 原生 vLLM 构建

完整固定源码保持保留，构建在另一个源码副本与隔离构建环境中尝试。当前没有 NVIDIA GPU、nvcc 或 CUDA 版 PyTorch；CUDA 构建检查明确阻止执行编译器，记录见 [vllm-cuda.json](linux-build/vllm-cuda.json)。没有生成 Blackwell CUDA wheel。

另外尝试原生 CPU 构建，实际进入 C++ 编译阶段。首次遇到 GitHub 源码归档缺少 setuptools-scm 版本信息，改用明确包含固定 commit 的本地开发版本 `0.0.dev0+gecd1e1255`（历史：ecd1e125 时期；当前固定源码目录为 `vllm-1c6a23c270ec8278efe23a0bdec04487c4718e5a`，见 `docs/upstream-lock.json`），未冒充上游正式发布版。

最终未产出完整 CPU wheel。实际 `g++` 头文件检查确认缺少 Linux CPU 依赖 `numa.h`；当前也没有 Rust 工具链。确认依赖不完整后主动停止正在编译 oneDNN 的探索性构建，没有把部分对象文件或上游依赖编译进度当成成功交付。见 [头文件编译错误](linux-build/cpu-header-probe.json)、[结果](linux-build/native-outcome.json) 和 [原始构建日志](linux-build/vllm-cpu-build.txt)。原始 vLLM 保存目录未参与写入，8,410 个文件仍完整未改，见 [校验](linux-build/vllm-integrity.json)。

本机探索性 CPU 环境使用 GCC 14.2、CMake 4.4.4、PyTorch 2.14.1+cpu；保存的上游构建需求指定 PyTorch 2.14.0，不能把此尝试当成固定发布工具链验收。CPU 编译也不建立 Blackwell/MXFP4/MTP 的 GPU 能力。

目标 GPU 机器需准备与固定 vLLM 版本一致的构建依赖、CUDA 开发工具链和编译器，再执行：

```bash
python tools/vllm_build.py --source /path/to/pinned/vllm --target cuda --execute
```

默认保留上游及继承的架构构建选择，不删除其他显卡源码。原生 vLLM 构建环境与 Oryn 运行/审计环境分开管理；不为尝试构建而降级已审计运行环境的依赖。

## 可信度边界

141 项 CPU 测试、静态审查、上游接口检查、Linux 构建与安装检查提供可复核的软件证据，不是“绝对无缺陷”的保证。实际模型的 Kernel forward、四种精度/KV 组合、128K、MTP、KV 搬运和长期稳定性仍须对应权重与 GPU 验收。

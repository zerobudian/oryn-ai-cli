# 构建验证记录

2026-10-24，Budian AI 0.2.0。

- Python 源码字节码编译成功，wheel 构建并在独立 venv 中安装，确认版本、模块位置、CLI 和中间件导入。venv 复用已有运行依赖，不是全依赖离线镜像。
- 33 项 CPU/模拟后端测试通过，完整输出见 cpu-test-output.txt。
- 独立 CPU 环境运行了真实 OpenJev-0.6B 的作者数值对照、decider-0.8b smoke，以及真实决策权重的超时中间件集成。安全质量和 GPU 时延未验收。
- 完整 vLLM 上游 Python 源码语法编译成功，原始 8,410 文件逐一校验无修改。
- vLLM/OpenJev/Decider 原始源码分片已实际重组并核对 SHA-256。第一方源码另有完整 Git 历史 bundle。
- 没有 NVIDIA GPU/NVCC；CUDA 原生编译未执行，构建计划明确阻断。没有主 35B 模型性能或 MTP 加速结果。

工具链和原始结果见 build-environment.json、upstream-lock.json 及对应 JSON 报告。

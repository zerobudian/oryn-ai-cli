# 构建验证记录

2026-10-23，Budian AI 0.1.1。

- Python 源码字节码编译：成功。
- 20 项 CPU/模拟后端测试：通过，完整输出见 cpu-test-output.txt。
- Python wheel 与源码 tar.gz：构建成功。
- wheel 在独立 venv 中安装：验证版本、模块实际位于 venv，以及 CLI/benchmark 入口。venv 复用当前环境已安装的运行依赖，不是无依赖离线运行包。
- 没有编译 CUDA 内核，没有执行真实模型推理或性能验收。

完整工具链版本记录见 build-environment.json。源码/历史备份、安装包和 SHA-256 清单置于最终交付目录。

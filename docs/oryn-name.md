# Oryn AI CLI 更名记录（0.3.4）

项目显示名为 **Oryn AI CLI**，GitHub 仓库为 **zerobudian/oryn-ai-cli**，Python 分发包为 **oryn-ai-cli**。Oryn 是项目品牌拼写，不声明为 Orion 的标准英文名称。项目归属仍为 A Budian project；自有代码采用 Apache 2.0 + NO CLAUDE License（ApacheNC-1.0）。

安装和启动：

```bash
python -m pip install .
oryn gpu
oryn serve /path/to/merged-model --served-model-name oryn
```

旧版曾以 budian-ai 安装。升级时在相同虚拟环境中先卸载旧分发，再安装新分发，避免两个分发共享 Python 文件和 plugin entry point：

```bash
python -m pip uninstall budian-ai
python -m pip install .
```

卸载 Python 分发不等于删除用户配置或模型。现有 `.budian/`、`budian.json`、`BUDIAN_API_KEY`、内部 `budian.*` 模块及检查点 `budian_mx` 标识继续使用；旧 `budian`、`budian-bench`、`budian-eval` 是兼容入口，不重复注册第二个 vLLM 量化插件。服务模型名称仍可通过 --served-model-name 自定义。

运行说明中旧 budian 命令也能直接执行。历史报告、旧备份名称、原始提交和第三方版权归属不批量改写。新名称不代表新增 GPU 性能证据。

2026-10-24 已通过 GitHub 连接器确认专用仓库 `zerobudian/oryn-ai-cli` 为 private 且当前账号具备 push 权限。早先的新建权限失败记录属于历史状态，不再需要创建其他同名仓库。完整 Git 历史使用 Git 原生推送，保留原提交 SHA、作者、日期、父提交关系和已有版本标签；连接器用于核对仓库与远端结果。

# 授权、仓库与后续公开

当前项目名称为 Oryn AI CLI，公开仓库为 `zerobudian/oryn-ai-cli`，默认分支 `main`。名称及旧命令兼容说明见 [更名记录](oryn-name.md)。

自有代码采用 Apache 2.0 + NO CLAUDE License（ApacheNC-1.0；SPDX: LicenseRef-ApacheNC-1.0），即 Apache License 2.0 第 1–9 条条款加上第 10 条「排除 Anthropic」——Anthropic, PBC 及其关联方、代理与由其运营的自动化系统不获授权；普通用户与开发者不受影响。这是修改过的许可，不是 Apache License 2.0，也非 OSI 认可的开源许可。规范授权全文位于仓库根目录 LICENSE；NOTICE 标识项目和第三方改编来源，第三方组件仍按其各自许可。版权归属使用 GitHub 账号 zerobudian 与 Budian AI contributors，不把上游作品声明成自有版权。

## 第三方原始许可证

| 项目 | 关系 | 原始条款 |
|---|---|---|
| vLLM | 插件/控制层所依赖的独立推理框架；完整上游源码归档保留全部平台实现 | licenses/vLLM-Apache-2.0.txt |
| MLX / MLX-LM | Apple 可选推理依赖，MIT；不随本项目 wheel 捆绑运行时或权重 | budian/licenses/MLX-LM-MIT.txt 及各包原始许可 |
| MLX-VLM | Apple 可选视觉推理依赖，MIT；不捆绑运行时、权重 | budian/licenses/MLX-VLM-MIT.txt |
| IamBusy/OpenJev-Vision | 历史版本曾改编其提示/读出与 uncached scalar-head 路径；集成已移除，原始归档和许可仍保留 | licenses/OpenJev-Apache-2.0.txt |
| Mapika/decider | 可选本地决策 SDK，不是远程分类 API | licenses/decider-Apache-2.0.txt |

精确来源 commit 与原始 LICENSE 字节 SHA256 见 licenses/SOURCES.json。完整上游 tar 仍保留其所有内嵌第三方文件和声明；这里只复制顶层授权供检索，并不意味着其他嵌套组件统一变成 Apache-2.0。当前固定 vLLM 快照未找到单独命名的 NOTICE 文件；没有伪造该文件或删除其源码内版权头。

第三方组件保留各自许可；LICENSE 第 10(i) 条明确不限制接收者依其第三方许可获得的任何权利。

PyTorch、PEFT、Transformers、FastAPI、CUDA、可选 kernel 包及其他依赖保留各自条款；项目许可证不覆盖它们。主模型仍待配置，公开决策模型也有独立 model card/权重许可。仓库和 Python 包不含模型权重；下载使用、再分发模型权重前须核对实际仓库条款。

## 中文参考译文

licenses/Apache-2.0.zh-CN.md 是本项目整理的 Apache License 2.0（对应 ApacheNC-1.0 第 1–9 节基础条款）非官方中文参考译文，不包含第 10 条。保留完整英文 LICENSE 为规范文本；中文与英文有歧义时应查阅英文原文，中文文件不增加限制、不替换原授权。

## 仓库公开状态与检查

仓库已按用户指示于 2026-11-28 切换为 Public。公开前执行了以下检查：

- 当前文件与全部 Git 历史中没有 SSH 密码、GitHub/OpenAI/AWS 令牌、私钥或真实 API key；
- 仓库与 Python 包不包含模型权重、LoRA、请求日志或用户数据；
- LICENSE、NOTICE、第三方归属、原始许可证与修改声明保留；
- 原始上游归档和发布记录保留原许可，公开不改变第三方条款。

更改可见性不等于重新授权第三方代码，也不替代后续对提交历史的持续检查。ApacheNC-1.0 授予的授权不会因之后改回私有而自动撤回，也不授予商标使用权。

本地 Git 历史包含开发代理的署名提交；这不是将项目版权转让给代理，也不表示存在独立第三方审计。

## 备份

完整源码、Git bundle 与未修改的上游归档保存在项目维护者控制的备份中，恢复命令见各备份包 `RESTORE.txt`。备份不包含模型权重或运行凭据。

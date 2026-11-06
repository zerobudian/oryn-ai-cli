# 授权、仓库与后续公开

当前项目名称为 Oryn AI CLI；已通过连接器确认用户创建的专用私有仓库为 zerobudian/oryn-ai-cli。下方“新建权限失败”保留为历史记录；无需再创建 budian-ai 仓库。名称及旧命令兼容说明见 [更名记录](oryn-name.md)。

用户已选择 Apache-2.0。自有代码的规范授权全文位于仓库根目录 LICENSE；NOTICE 标识项目和第三方改编来源。版权归属使用 GitHub 账号 zerobudian 与 Budian AI contributors，不把上游作品声明成自有版权。

## 第三方原始许可证

| 项目 | 关系 | 原始条款 |
|---|---|---|
| vLLM | 插件/控制层所依赖的独立推理框架；完整上游源码归档保留全部平台实现 | licenses/vLLM-Apache-2.0.txt |
| MLX / MLX-LM | Apple 可选推理依赖，MIT；不随本项目 wheel 捆绑运行时或权重 | budian/licenses/MLX-LM-MIT.txt 及各包原始许可 |
| MLX-VLM | Apple 可选视觉推理依赖，MIT；不捆绑运行时、权重 | budian/licenses/MLX-VLM-MIT.txt |
| IamBusy/OpenJev-Vision | budian/openjev06.py 改编了其提示/读出与 uncached scalar-head 路径；修改点写在 NOTICE 与第三方声明中 | licenses/OpenJev-Apache-2.0.txt |
| Mapika/decider | 可选本地决策 SDK，不是远程分类 API | licenses/decider-Apache-2.0.txt |

精确来源 commit 与原始 LICENSE 字节 SHA256 见 licenses/SOURCES.json。完整上游 tar 仍保留其所有内嵌第三方文件和声明；这里只复制顶层授权供检索，并不意味着其他嵌套组件统一变成 Apache-2.0。当前固定 vLLM 快照未找到单独命名的 NOTICE 文件；没有伪造该文件或删除其源码内版权头。

PyTorch、PEFT、Transformers、FastAPI、CUDA、可选 kernel 包及其他依赖保留各自条款；项目许可证不覆盖它们。主模型仍待配置，公开决策模型也有独立 model card/权重许可。仓库和 Python 包不含模型权重；下载使用、再分发模型权重前须核对实际仓库条款。

## 中文参考译文

licenses/Apache-2.0.zh-CN.md 是本项目整理的非官方中文参考译文。保留完整英文 LICENSE 为规范文本；中文与英文有歧义时应查阅英文原文，中文文件不增加限制、不替换原授权。

## 私有仓库能否公开

通常可以。拥有仓库管理权限的账号可在 GitHub Settings → General → Danger Zone → Change repository visibility 改为 Public。组织或企业策略可能限制操作。更改可见性不等于重新授权第三方代码，也不替代对全部提交历史的检查。

本次仅获准建立和写入私有仓库，不执行公开切换。公开前核对仓库及全部 Git 历史中没有密钥、私有模型/LoRA、请求日志或未授权材料，保留 LICENSE、NOTICE、第三方归属和修改声明。Apache-2.0 不要求现在公开源码；已经授予的授权不会因之后改回私有而自动撤回，也不授予商标使用权。

本地 Git 历史使用开发代理署名记录修改；这不是将项目版权转让给代理，也不表示存在独立第三方审计。

## 当前远端权限与备份

当前连接器可操作已授权仓库，但没有新建仓库工具。2026-10-24 使用同账号已授权 GitHub CLI 尝试创建 zerobudian/budian-ai 私有仓库时，GitHub 返回 `Resource not accessible by integration (createRepository)`。因此不能宣称远端仓库已经创建。账号所有者创建空私有仓库并使连接器可访问后，可上传到该专用仓库；不会占用其他无关仓库。

0.3.2 完整备份已保存到 [Google Drive 目录](https://drive.google.com/drive/folders/1Bgwa5quzFl7BAn9kfflIVbyGSBqsxyDI)，三段归档均已下载回读并重组验证，包含完整 Git bundle 和未修改的上游源码。0.3.3 授权文档属于后续提交，须用后续源码补充包恢复，不能误认为已在旧版 ZIP 内。备份与恢复命令见各包 RESTORE.txt。

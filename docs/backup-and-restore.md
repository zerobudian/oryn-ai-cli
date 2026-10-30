# 备份与恢复

审计前先保存本地提交，并推送 GitHub 默认分支，再上传完整 Git bundle 到用户 Google Drive。原始主分支历史保持不变；未强推、未压缩历史。

## 本轮审计前检查点

- Commit：`01a3c651107328ba5255c259c9d2c64a909020d8`。
- [完整历史 bundle](https://drive.google.com/file/d/1X_gT8gWvnV43Mp2wY9nqM1Ew6G12UkNQ/view)：73,808,618 字节，包含全部 16 个 refs 和完整历史，包括项目保存的第三方源码归档。
- [SHA256 校验文件](https://drive.google.com/file/d/1_aUW3mcreMSojt4Jv_oESMlFpv2u3P14/view)。SHA256：`c9b277ee5171285cd8e370b0ce17bce4a415d7dafea2aa690117438919994a5d`。
- 本地执行 `git bundle verify` 成功，云端 metadata 读回核对 ID、目录和大小。没有声称对云端下载后的全部字节做过二次哈希验证。

下载两个文件到同一目录，bundle 文件名保留为 `oryn-ai-cli-pre-audit-01a3c65-complete-history.bundle`。浏览器若附加 `.bin`，先改回该名称。

```bash
sha256sum -c oryn-ai-cli-pre-audit-01a3c65.bundle.sha256
git bundle verify oryn-ai-cli-pre-audit-01a3c65-complete-history.bundle
git clone --branch main oryn-ai-cli-pre-audit-01a3c65-complete-history.bundle oryn-restored
cd oryn-restored
git log -5 --oneline
```

这是修改前的恢复点；本轮修复和后续提交以 GitHub main 为最新代码。恢复某次状态先建独立目录或分支，不用 reset/强推覆盖当前工作。

## 日常本地备份

```bash
git status --short
git bundle create ../oryn-current.bundle --all
git bundle verify ../oryn-current.bundle
# 在 bundle 所在目录生成可搬迁的校验文件
cd ..
sha256sum oryn-current.bundle > oryn-current.bundle.sha256
```

bundle 保存已提交对象和 refs，不包含未提交/未跟踪文件、外部下载的模型、真实 adapter、机器环境、未追踪密钥或操作系统数据。先检查工作区并提交应保存的代码；模型及其授权、校验和训练来源另行备份。不要为“完整备份”把 API key 或用户请求日志加入 Git。

GitHub 远程：`https://github.com/zerobudian/oryn-ai-cli`。从 bundle 克隆后的 origin 指向本地 bundle；需要恢复远程时显式设置该 URL，先 fetch 并检查分支，再决定后续同步，不强制覆盖远程。

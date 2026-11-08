# 备份与恢复

## 0.6.2 追加验证

基线 main `9e6af4bc89977666ccb6ef08a0db5fbcb6d38002`，计划提交 `72b6555`，标签 `checkpoint/pre-closure-062`。修改前 [完整历史](https://drive.google.com/file/d/1b2odQeq-ZW8g7P8u7PIutrkcAzIGlCrT/view) 78,978,879 字节，SHA256 `6514ec2044e242318705d38db78ba307035412ad6effc8d7c27062f25fc552a1`，本地 bundle verify 与云端元数据读回通过。

本轮通过连接器重新取回 0.6.1 ZIP 与 bundle 的实际字节，独立下载重算 SHA256，均匹配原回执；用下载所得文件恢复出同一 main 的 452 个文件并通过 Git fsck。旧回执保留其生成时“仅元数据验证”的事实；补充证据见本轮 audit-0.6.2 中的 cloud-061 记录。短效下载签名不进入 Git、日志和报告。0.6.2 最终制品的云端字节结果另绑定新回执，不用旧版本结果代替。

审计前先保存本地提交，并推送 GitHub 默认分支，再上传完整 Git bundle 到用户 Google Drive。原始主分支历史保持不变；未强推、未压缩历史。

## 0.6.1 检查点与自动恢复

基线 main `232855e3d99042f6d2ffea4e400b9132083369c6`；修改前计划提交 `12d374fd9046bd46cb7f063cbbb7fa38a98021a7`，本地标签 `checkpoint/pre-delivery-061`。
[修改前完整历史](https://drive.google.com/file/d/1FUihbUfoAyDUTlHV4pYOTFwL-GJcz8eU/view) SHA256：`2a4883a9dc970ac6ecfcee798a456c76a225a88b19ef6a59ded26f9b6d5c3b3d`。本地 bundle verify 和 Drive 目录/大小读回已执行，未下载云端字节独立重算哈希。

本轮新增 [可重复生成/恢复验收](delivery-verification.md)，不用手工复制 release 包到 dist。最终 main、CI、ZIP、历史和云端 ID 仍以本轮交付回执为准；旧回执和版本包保留，不覆写。

## 0.6.0 修改前检查点

- 基线 main：`aa2c1bc3479c79f8d5d6018ea48b58fabfa41971`；计划提交 `fb92fe627c8b45309d2010ab7d5ba80027fc75d7`；本地标签 `checkpoint/pre-adaptive-060`。
- [完整历史 bundle](https://drive.google.com/file/d/15valgPneO39cTV0wMOQ6OmyZatxfBYjo/view)：76,911,359 字节，包含计划与此前完整历史。
- 本地 SHA256：`d1029fa918cca2d396accd15d0e0456b23b459b35b826791e8c86807b3da06a9`。已执行 bundle verify，Drive 读回核对目录与大小；未独立下载云端字节重算哈希。

0.6.0 最终源码、历史和 SHA256 将绑定实际 main 合并提交，具体 ID 在交付回执中，不把修改前检查点说成最终版本。服务运行配置的最近就绪恢复见 [自适应服务](adaptive-serving.md)，它与 Git 历史恢复、模型备份是不同对象。

## 历史审计前检查点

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

# 独立监控与受控发布

0.8.0 的 `service-install` 为新部署生成推理和监控两个独立的 systemd 用户单元。默认名称为 `oryn.service` 与 `oryn-monitor.service`。两者均随用户服务管理器启动，监控没有绑定推理服务的退出生命周期。开机未登录启动仍依赖目标机器的 linger 设置。

## 首次安装

先在准备好 CUDA/vLLM 的环境完成一次真实模型启动和生成，保存绝对配置路径，再安装服务。

```bash
oryn --config /absolute/path/oryn.json service-install --start
```

安装器输出 `deployment_root`。保留这个目录及控制器所在的 Python 环境。监控读取初始化时的稳定配置快照，并从原 EnvironmentFile 或权限为 0600 的自动生成 API key 文件取得凭据。无需浏览器输入密钥。推理加载失败、恢复耗尽或监督器退出后，8008 仍可显示阶段、最近就绪时间和中断记录。

既有同名单元会保留并报错。迁移旧安装时，在维护会话中停止旧单元、保留其配置和环境，并为新安装指定一个新名称。确认新部署正常后再禁用旧单元。容器和未提供用户 systemd 的机器可使用平台进程管理器，分别运行 `oryn dashboard` 和带 `ORYN_EXTERNAL_DASHBOARD=1` 的推理服务。

## 登记候选环境

在独立 Python 环境安装候选 Oryn 和匹配的 vLLM/PyTorch，保留原环境和模型目录。复制原服务配置并按需设置候选模型引用。API、后端、监控端口、凭据变量和 state_dir 保持同一位置。

```bash
oryn release-stage --deployment-root /absolute/deployment/root \
  --python /absolute/path/new-venv/bin/python \
  --candidate-config /absolute/path/candidate.json --name candidate-1
oryn release-status --deployment-root /absolute/deployment/root
```

清单保存 Python 可执行文件校验值、Python 版本、包版本清单、Oryn 文件 SHA256、解析后的配置，以及模型路径/Revision 和元数据 SHA256。权重文件记录大小和修改时间。权重内容完整性继续由模型下载校验与模型验收承担，清单中的 `weights_content_hashed=false` 明确标记这一范围。环境或引用漂移会阻止加载。

## 验证、切换和回退

```bash
oryn release-activate candidate-1 --deployment-root /absolute/deployment/root --timeout 600
oryn release-rollback --deployment-root /absolute/deployment/root --timeout 600
```

激活先确认当前版本仍可生成，写入可恢复的维护意图，再停止旧实例、启动候选，核对模型名称并执行固定的少量 token 生成。API key 取自当前环境或原自动生成文件。自定义凭据使用原有环境变量传入，不写入发布清单。验证完成后原子提交活动版本指针，保留上一版本。重复激活已确认版本只重新验证，不重启或覆盖上一版本。未完成的恢复事务会阻止新候选登记和切换。

候选加载或生成检查失败时，先停止候选并完成服务管理器的进程清理，再恢复旧环境和配置并再次检查。成功回退返回 `rolled_back`，CLI 退出码为 2，便于自动化识别本次升级失败。显式回退允许当前版本已经不可用。原环境恢复也失败时，记录 `rollback_failed` 并等待处理。

此流程使用单卡维护窗口，API 在停止和重新加载期间可暂时无法连接。旧环境与模型目录需要持续保留，包版本清单用于漂移检查。最小生成先使用 Chat Completions；明确的协议/模板不支持错误允许改用原始 Completions，不对执行失败、超时或 5xx 这样回退。非空文本、推理文本或正数的生成 token 计数用于确认输出通路；短探针可能仅产生特殊 token，因此不属于质量评测。模型质量、MTP、264K 和吞吐由各自验收确定。

## 升级中断的恢复

活动指针、维护意图和清单通过同步文件与目录后原子替换保存。候选运行期间关联升级进程 PID 和启动时间。升级进程退出时，未确认的候选会停止，服务重新选择已确认版本。独立监控后台也能发现维护窗口内中断的操作，在旧服务已经停止的情况下恢复已确认版本。公开 HTTP 接口仍只读，后台只处理预先持久化的发布意图。

停止整组服务时先停止监控，再停止推理，以便完成进行中的恢复操作。

```bash
systemctl --user stop oryn-monitor.service
systemctl --user stop oryn.service
```

## 持续 CPU 故障验收

```bash
python tools/validate_lifecycle.py --cycles 50 --duration-seconds 600 --output lifecycle.json
python tools/validate_service_soak.py --duration-seconds 600 --fault-interval-seconds 20 --output processes.json
```

第一项持续混合成功、错误、排队取消、流式取消和超时，采样 Python 分配、RSS、文件句柄和预约。第二项启动真实监督器、独立监控和合成推理进程，循环中断后端、监督器与监控，确认监控在推理退出后可访问，并检查资源与所有自有进程的清理。每项默认允许 32MiB 的进程增长，文件句柄与任务数另有检查，原始样本保留在报告中。

进程测试由测试驱动模拟服务管理器的进程组清理和重新启动。实际 systemd 开机、断电、CUDA/Metal 及真实模型负载需要在目标机器另行验收。

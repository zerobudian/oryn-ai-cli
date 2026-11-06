# 可选 vLLM 上游执行补丁

固定原始来源：vllm-project/vllm `ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77`，Apache-2.0。原始完整归档和其中的所有架构/第三方源码保持不变。这里只提供单文件、可逆的实验补丁；没有发布到 vLLM 官方仓库。

## 0001：SM120 MTP 置信度非阻塞 D2H

固定上游的 AdaptiveVerificationManager.record_confidences 每步等待另一份双缓冲 D2H event 完成，随后切换供 CPU 预算估计读取的缓冲。补丁增加显式开关：当 event 未完成时，刷新当前 GPU 置信度，但保持已完成的 CPU 估计、待重置列表和缓冲索引，不等待、不覆盖 in-flight staging buffer，也不再排入一份 D2H。event 完成后照常处理请求重置、换槽和复制。

该数据用于预算估计；目标模型 sampler/rejection verifier、预算分配和费用数学没有改动。但不同预算与调度可能影响执行轨迹，因此仍需质量和 CUDA 顺序验收，不能凭代码比较承诺数值/质量或速度。

只有显式 `ORYN_MTP_NONBLOCKING_D2H=1` 且当前 GPU capability==(12,0) 才进入新路径，默认仍阻塞。Oryn 服务还要求全体选中 GPU 都为 SM120、已开启 adaptive MTP、安装文件匹配补丁后的精确 SHA256。没有实际 GPU 测试，故配置 `mtp_nonblocking_confidence_copy` 默认 false。其他架构和关闭开关时继续原路径。

## 应用、编译、撤销

```bash
# 对独立解包目录检查；默认不修改
python tools/apply_upstream_patches.py --source /path/to/unpacked-vllm
python tools/apply_upstream_patches.py --source /path/to/unpacked-vllm --apply

# 在具备匹配工具链的 Linux GPU 设备上构建、安装（本轮未编译 CUDA）
python tools/vllm_build.py --source /path/to/unpacked-vllm \
  --target cuda --cuda-arch-list 12.0 --cuda-version-ceiling 13.0 --execute
# 安装构建出的 vLLM wheel 后，以实际模型配置显式开启
oryn config set mtp_nonblocking_confidence_copy true
oryn preflight

# 先停服务并关闭实验开关；撤销源码后重新构建/安装或使用原版 wheel
oryn stop
oryn config set mtp_nonblocking_confidence_copy false
python tools/apply_upstream_patches.py --source /path/to/unpacked-vllm --revert
```

不传架构列表继续保留上游构建目标；示例 12.0 只表示当前单卡构建选择，不删除其他架构源码。工具先验证原始/补丁后文件哈希，拒绝未知修改；应用与撤销幂等，原子替换单个文件。正在运行的 Python 已加载代码不会随源文件撤销而热更新，必须停止并重启。

可读 diff：[0001](0001-sm120-mtp-nonblocking-confidence-copy.patch)。机器可读前后哈希和上下文：budian/patches/mtp-sm120.json。CPU 状态机回归检查未完成 event 无等待、GPU 置信度更新、请求 reset 不丢失、槽位不提前切换，以及关闭开关与原函数行为一致；这不证明实际 CUDA stream/event 顺序、硬件收益或真实模型表现。

# 显式 FP8 / LoRA / MX 转换接口（0.3）

这是可执行的通用张量转换实现，不是针对尚未提供的私有模型生成的最终量化配方。转换不执行仓库 Python、模型 forward 或远程代码。所有名称、FP8 scale 和运行模块前缀必须来自实际权重；不自动套用 Qwen 版本规则。

0.3.10 补充：所有 F8/F4 低精度源均须使用受支持的显式反量化，不能直接转型来忽略缩放；FNUZ/E8M0/F4 的头部可识别不代表已实现其任意转换。MX roundtrip 必须有限，误差在 FP64 计算，非有限产物不发布，manifest 不允许 Infinity/NaN。完整 BF16 模型不是发行目标，但转换参考和敏感层所需 BF16/F32 路径保留。

0.3.11 只新增 [NVFP4 原生加载兼容](nvfp4-compatibility.md)，不新增转换器。已识别的 NVFP4 源不能交给 MX convert 处理，NVFP4 不属于当前测试/验收矩阵。

## 使用顺序

1. 将配置 repository.path 指向真实基础/已合并模型。
2. `budian conversion-template --adapter /adapter --output recipe.json` 生成包含全部张量及来源哈希的模板。多个 adapter 按命令行顺序提供，索引从 0 开始。
3. 配置每个张量的 target：BF16、F32、MXFP4、MXFP8、preserve 或 drop。preserve 适合无需转换的高精度/整数辅助张量；已经量化的权重应显式反量化。旧量化 scales 必须在消费后显式 drop，不能随意把旧缩放留给新 loader。
4. 为每个 LoRA 目标写 updates，modules_to_save 写 replacement；每个 adapter 张量都必须被消费，包括 MTP，未消费则失败。更新的 alpha/rank/rs/transpose 必须与训练配置一致，转换工具不会从商品模型名推断它们。
5. 为每个 MX 权重写 runtime_groups，键为真实 vLLM 模型中的精确模块前缀，weights 列出该 fused/routed 模块消费的所有 checkpoint 权重。所有 MX 权重须恰好映射一次；同一 fused 模块不能混用精度。
6. `budian convert --recipe recipe.json --adapter /adapter --output /new/model`。输入哈希必须匹配，输出必须是输入以外的新目录；失败清理 staging，成功使用 Linux renameat2 原子且不覆盖发布。

## 单个张量字段示例

下面是字段说明用的示例，名称不是任何真实 Qwen 模型的排除表。实际完整 recipe 应由模板生成。

```json
{
  "target": "MXFP8",
  "dequant": {
    "format": "FP8", "scale": "ACTUAL_SCALE_TENSOR",
    "layout": "block", "block": [128, 128], "operation": "multiply"
  },
  "updates": [{
    "adapter": 0, "a": "ACTUAL_LORA_A", "b": "ACTUAL_LORA_B",
    "rank": 16, "alpha": 32, "rs": false, "transpose": false
  }]
}
```

FP8 layout 可为 tensor、channel（指定 axis）、block（显式最后两轴块大小）。必须指定 multiply/divide，不能由 `scale_inv` 字符串猜乘除语义。输入 MXFP4/MXFP8 可通过 dequant.format 和 scale 显式还原。

DoRA 在 update 中加 magnitude 指向实际 adapter 张量；同一目标只允许一个 DoRA 更新，按输出通道范数应用。rs=true 使用 alpha/sqrt(rank)，否则 alpha/rank。transpose=true 用于 fan_in_fan_out。算法在 FP32 合并，不直接向 FP8 打包字节加 delta。

fused 目标可加 `slice: [[start, stop], ...]`，覆盖每轴、步长为 1；只更新指定区间。A/B 可加 a_transform/b_transform 数组，支持 `{"op":"permute","dims":[...]}`、reshape/shape、slice/ranges，用于实际专家/投影布局。形状不匹配直接失败，不自动转置/广播到不同 base shape。

modules_to_save 使用 `replacement: {"adapter":0,"tensor":"ACTUAL_TENSOR"}`，必须与原张量 shape 相同，不能同时叠加 updates。

## 序列化和加载

- MX block 固定最后一轴 32，不自动 padding；仅 2D/3D 权重。
- MXFP4 值为 E2M1，两个值打包成 U8，先低 nibble 后高 nibble；scale 为 E8M0 U8，偏置 127，保留 255 非有限码不使用。
- MXFP8 值为实际 float8_e4m3fn，scale 同上。采用 ceil(log2(amax/max_finite)) 选择 scale；不与普通 FP8 或 FP8 KV 共用元数据。
- 权重与 `.weight_scale` 写入 safetensors，生成 shard index、新 quantization_config 和 budian-conversion.json。来源、完整 recipe、输出哈希及逐张量 roundtrip 误差可审计；quality_status/kernel_status 分别保持未评测/未执行。
- budian_mx 是标准 vLLM general plugin，类位于可导入的顶层模块，支持 spawned worker 序列化。插件按 runtime_groups 精确派发上游 MXFP4 MoE、ModelOpt MXFP8 linear/MoE、高精度方法及独立 KV scale 方法。
- 插件面向 upstream-lock.json 的 vLLM 快照；其私有内部 API 变化后须重跑 source-contract 并复核。MXFP4 linear、未知模块类型与不匹配 dtype 明确报错。实际 kernel 的硬件/shape 限制由上游选择器继续检查。

内存按单张量处理，但单个 fused expert 张量仍可能很大，且 FP32 合并和误差计算需要多个工作缓冲；这不是低内存保证。转换成功不证明 LoRA 语义映射、模型 forward、质量或 GPU 加速正确。原始权重始终保留，可再次生成 BF16/F32 产物作为其他 GPU 的兼容路线。

0.3.12 将 roundtrip 误差统计的 FP64 向量缓冲按最多 1,048,576 元素分块；保留 FP64 相减及稳定的平方和汇总，不改 MX 编码或权重结果。源张量、量化/重建张量仍需相应内存，不能据此保证任意 fused expert 在 90GB RAM 内转换成功。独立 CPU 合成比较及重跑工具见 [优化记录](autodl-5090-optimization.md)。

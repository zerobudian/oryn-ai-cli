"""Explicit, offline tensor conversion. No model-family exclusions or remote code.

The recipe names every input tensor and every adapter update. Tensor-at-a-time
processing bounds memory by the largest tensor (plus its float32 work buffers).
"""
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from .model import digest, headers, inspect_model
from .config import finite_number

FORMATS = {"BF16", "F32", "preserve", "MXFP4", "MXFP8"}


def roundtrip_error(source, reconstructed, chunk_elements=1 << 20):
    """Bound FP64 statistic buffers independently of a fused expert's size."""
    import torch
    if (source.shape != reconstructed.shape or not source.numel() or
            type(chunk_elements) is not int or chunk_elements < 1):
        raise ValueError("invalid roundtrip statistic shape or chunk size")
    elements = source.numel()
    original, actual = source.reshape(-1), reconstructed.reshape(-1)
    maximum, squares = 0., []
    for start in range(0, elements, chunk_elements):
        stop = min(start + chunk_elements, elements)
        difference = actual[start:stop].double() - original[start:stop].double()
        if not torch.isfinite(difference).all():
            raise ValueError("nonfinite MX roundtrip")
        maximum = max(maximum, difference.abs().max().item())
        squares.append(difference.square().sum().item())
    mean_square = math.fsum(squares) / elements
    if not math.isfinite(mean_square):
        raise ValueError("nonfinite MX roundtrip statistics")
    return {"max_abs": maximum, "rmse": math.sqrt(mean_square)}


def inventory(root):
    tensors = {}
    for path in sorted(Path(root).glob("*.safetensors")):
        for name, info in headers(path).items():
            if name in tensors:
                raise ValueError(f"duplicate tensor: {name}")
            tensors[name] = {**info, "file": path.name}
    if not tensors:
        raise ValueError("no safetensors tensors")
    return tensors


def template(base):
    report = inspect_model(base, full_hash=True)
    reject_packed_source(report)
    return {"schema": 1, "base_fingerprint": report["fingerprint"],
            "adapter_fingerprints": [], "runtime_groups": {},
            "tensors": {n: {"target": "preserve", "role": v["role_candidate"],
                            "updates": []} for n, v in report["tensors"].items()},
            "note": "Set explicit dequantization and adapter tensor mappings before converting; no inferred FP8 scales or LoRA targets."}


def reject_packed_source(report):
    quant = report.get('quantization_config')
    method = quant.get('quant_method') if isinstance(quant, dict) else None
    if isinstance(method, str) and method.lower() in {'awq', 'gptq'}:
        raise ValueError('packed AWQ/GPTQ sources require their native loader; MX conversion is unsupported')
    if any(name.endswith(('.qweight', '.qzeros', '.weight_packed')) and
           value['dtype'] in {'I8', 'I16', 'I32', 'I64', 'U8', 'U16', 'U32', 'U64'}
           for name, value in report['tensors'].items()):
        raise ValueError('packed integer weight storage requires a supported format-specific converter')


def adapter_fingerprint(root):
    root = Path(root)
    files = sorted(root.glob("*.safetensors"))
    if not files or not (root / "adapter_config.json").is_file():
        raise ValueError("adapter weights/config missing")
    files.append(root / "adapter_config.json")
    return {p.name: digest(p) for p in files}


def validate_recipe(recipe, tensors, adapters=()):
    if not isinstance(recipe, dict) or recipe.get("schema") != 1 or not isinstance(recipe.get("tensors"), dict) or set(recipe["tensors"]) != set(tensors):
        raise ValueError("recipe schema/coverage mismatch: name every source tensor exactly")
    used, names = set(), set()
    quantized = set()
    for name, spec in recipe["tensors"].items():
        if not isinstance(spec, dict) or not isinstance(spec.get("updates", []), list):
            raise ValueError("tensor specifications must be objects with update arrays")
        if "dequant" in spec and not isinstance(spec["dequant"], dict):
            raise ValueError("dequant must be an explicit object")
        target = spec.get("target")
        if target == "drop":
            if spec.get("updates") or spec.get("replacement"):
                raise ValueError("dropped tensors cannot have updates/replacement")
            continue
        if target not in FORMATS:
            raise ValueError(f"unsupported target for {name}")
        output = spec.get("output", name)
        if not isinstance(output, str) or not output or output in names:
            raise ValueError("duplicate/invalid output tensor name")
        names.add(output)
        if target.startswith("MXFP"):
            shape = list(tensors[name]["shape"])
            if spec.get("dequant", {}).get("format") == "MXFP4" and shape:
                shape[-1] *= 2
            if not output.endswith(".weight") or len(shape) not in {2, 3} or any(d < 1 for d in shape) or shape[-1] % 32:
                raise ValueError("MX requires 2D/3D .weight with last dimension divisible by 32; no silent padding")
            scale = output[:-7] + ".weight_scale"
            if scale in names:
                raise ValueError("scale output collision")
            names.add(scale)
            quantized.add(output)
        if spec.get("updates") and target == "preserve":
            raise ValueError("LoRA merge requires an explicit high precision or MX output")
        for update in spec.get("updates", []):
            if not isinstance(update, dict):
                raise ValueError("adapter updates must be objects")
            index = update.get("adapter")
            if type(index) is not int or not 0 <= index < len(adapters):
                raise ValueError("invalid adapter index")
            for key in ("a", "b"):
                if not isinstance(update.get(key), str) or update[key] not in adapters[index]:
                    raise ValueError("missing adapter A/B tensor")
                used.add((index, update[key]))
            alpha, rank = update.get("alpha"), update.get("rank")
            if type(rank) is not int or rank < 1 or not finite_number(rank) or not finite_number(alpha):
                raise ValueError("explicit finite alpha and positive rank required")
            for flag in ("rs", "transpose"):
                if flag in update and type(update[flag]) is not bool:
                    raise ValueError("rs/transpose must be boolean")
            if update.get("magnitude"):
                if update["magnitude"] not in adapters[index] or len(spec["updates"]) != 1:
                    raise ValueError("DoRA requires one update and an explicit magnitude tensor")
                used.add((index, update["magnitude"]))
        replacement = spec.get("replacement")
        if replacement:
            index, key = replacement["adapter"], replacement["tensor"]
            if type(index) is not int or not 0 <= index < len(adapters) or key not in adapters[index]:
                raise ValueError("invalid modules_to_save replacement")
            if spec.get("updates"):
                raise ValueError("replacement and LoRA update cannot both own a tensor")
            used.add((index, key))
    # Fail on every unconsumed trained tensor, including MTP and modules_to_save.
    if used != {(i, n) for i, ts in enumerate(adapters) for n in ts}:
        raise ValueError("adapter coverage mismatch: every trained tensor must be consumed")
    groups = recipe.get("runtime_groups", {})
    if not isinstance(groups, dict):
        raise ValueError("runtime_groups must be an object")
    grouped = []
    for prefix, group in groups.items():
        if not isinstance(prefix, str) or not prefix or not isinstance(group, dict) or group.get("format") not in {"MXFP4", "MXFP8"}:
            raise ValueError("invalid exact runtime prefix/format")
        weights = group.get("weights", [])
        if not weights:
            raise ValueError("runtime group must list checkpoint weights")
        for output in weights:
            source = next((n for n, s in recipe["tensors"].items() if s.get("output", n) == output and s["target"] != "drop"), None)
            if source is None or recipe["tensors"][source]["target"] != group["format"]:
                raise ValueError("runtime group disagrees with tensor precision")
        grouped.extend(weights)
    if set(grouped) != quantized or len(grouped) != len(quantized):
        raise ValueError("every MX weight must belong to exactly one explicit runtime group")
    return True


def quantize_mx(weight, kind):
    """OCP values, per-32 E8M0 scale, row major, low nibble first for E2M1.

    ceil(log2(amax/max_finite)) scaling matches vLLM's MXFP8 torch reference.
    MXFP4 nearest-even tie selection is explicit, including subnormal 0.5.
    """
    import torch
    if kind not in {"MXFP4", "MXFP8"} or weight.ndim not in {2, 3} or weight.shape[-1] % 32:
        raise ValueError("invalid MX format/shape")
    weight = weight.float()
    if not torch.isfinite(weight).all():
        raise ValueError("nonfinite source weight")
    blocks = weight.reshape(*weight.shape[:-1], -1, 32)
    maximum = 6.0 if kind == "MXFP4" else 448.0
    amax = blocks.abs().amax(-1).clamp(min=torch.finfo(torch.float32).tiny)
    encoded = (torch.ceil(torch.log2(amax / maximum)) + 127).clamp(0, 254).to(torch.uint8)
    scales = torch.exp2(encoded.float() - 127)
    normalized = blocks / scales.unsqueeze(-1)
    if kind == "MXFP8":
        values = normalized.clamp(-448, 448).reshape(weight.shape).to(torch.float8_e4m3fn)
    else:
        levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=weight.device)
        absolute = normalized.abs().clamp(max=6)
        codes = torch.zeros_like(absolute, dtype=torch.uint8)
        best = torch.full_like(absolute, float("inf"))
        # Even codes win exact ties. Avoid allocating [..., 32, 8] work buffers.
        for index in (0, 2, 4, 6, 1, 3, 5, 7):
            distance = (absolute - levels[index]).abs()
            choose = distance < best
            codes = torch.where(choose, index, codes).to(torch.uint8)
            best = torch.minimum(best, distance)
        codes |= torch.signbit(normalized).to(torch.uint8) << 3
        codes = codes.reshape(weight.shape)
        values = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return values.contiguous(), encoded.contiguous()


def dequantize_mx(values, scales, kind):
    import torch
    if scales.dtype != torch.uint8 or (scales == 255).any():
        raise ValueError("invalid E8M0 scales")
    if kind == "MXFP4":
        if values.dtype != torch.uint8:
            raise ValueError("MXFP4 values must be uint8")
        codes = torch.stack((values & 15, values >> 4), dim=-1).flatten(-2)
        levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=values.device)
        decoded = levels[(codes & 7).long()] * torch.where(codes & 8 != 0, -1., 1.)
    elif kind == "MXFP8" and values.dtype == torch.float8_e4m3fn:
        decoded = values.float()
    else:
        raise ValueError("invalid MX values/format")
    if tuple(scales.shape) != (*decoded.shape[:-1], decoded.shape[-1] // 32):
        raise ValueError("MX scale shape mismatch")
    return (decoded.reshape(*scales.shape, 32) * torch.exp2(scales.float() - 127).unsqueeze(-1)).reshape(decoded.shape)


def dequantize_source(weight, spec, read):
    import torch
    kind = spec.get("format")
    if kind in {"MXFP4", "MXFP8"}:
        return dequantize_mx(weight, read(spec["scale"]), kind)
    if kind != "FP8" or weight.dtype not in {torch.float8_e4m3fn, torch.float8_e5m2}:
        raise ValueError("unknown FP8 storage; specify the actual format")
    scale = read(spec["scale"]).float()
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid positive FP8 scale")
    mode = spec.get("layout")
    if mode == "tensor":
        if scale.numel() != 1:
            raise ValueError("per-tensor scale must have one element")
        scale = scale.reshape(())
    elif mode == "channel":
        axis = spec["axis"]
        if type(axis) is not int or not 0 <= axis < weight.ndim or scale.numel() != weight.shape[axis]:
            raise ValueError("per-channel scale shape mismatch")
        shape = [1] * weight.ndim
        shape[axis] = weight.shape[axis]
        scale = scale.reshape(shape)
    elif mode == "block":
        block = spec["block"]
        if len(block) != 2 or any(type(n) is not int or n < 1 for n in block) or weight.ndim < 2:
            raise ValueError("invalid FP8 block shape")
        expected = (*weight.shape[:-2], math.ceil(weight.shape[-2] / block[0]), math.ceil(weight.shape[-1] / block[1]))
        if tuple(scale.shape) != expected:
            raise ValueError("block scale shape mismatch")
        scale = scale.repeat_interleave(block[0], -2).repeat_interleave(block[1], -1)[..., :weight.shape[-2], :weight.shape[-1]]
    else:
        raise ValueError("explicit FP8 scale layout required")
    if spec.get("operation") == "multiply":
        return weight.float() * scale
    if spec.get("operation") == "divide":
        return weight.float() / scale
    raise ValueError("explicit scale multiply/divide operation required")


def merge_update(weight, a, b, update, magnitude=None):
    import torch
    rank = update["rank"]
    if a.ndim < 2 or b.ndim != a.ndim or a.shape[-2] != rank or b.shape[-1] != rank:
        raise ValueError("LoRA rank/shape mismatch")
    delta = b.float() @ a.float()
    if update.get("transpose", False):
        delta = delta.transpose(-1, -2)
    if delta.shape != weight.shape:
        raise ValueError("LoRA delta does not match base shape; fused/sliced projections require an explicit prior layout transform")
    result = weight.float() + delta * (update["alpha"] / (math.sqrt(rank) if update.get("rs", False) else rank))
    if magnitude is not None:
        axis = -2 if update.get("transpose", False) else -1
        norm = torch.linalg.vector_norm(result, dim=axis, keepdim=True)
        if (norm == 0).any() or magnitude.numel() != norm.numel():
            raise ValueError("invalid DoRA magnitude/norm shape")
        result = result * (magnitude.float().reshape(norm.shape) / norm)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite merged weight")
    return result.contiguous()


def transform(value, operations):
    """Explicit layout changes for real fused/expert adapter layouts."""
    for operation in operations:
        kind = operation["op"]
        if kind == "reshape":
            value = value.reshape(operation["shape"])
        elif kind == "permute":
            value = value.permute(operation["dims"])
        elif kind == "slice":
            value = value[tensor_slice(value.shape, operation["ranges"])]
        else:
            raise ValueError("unsupported explicit layout transform")
    return value.contiguous()


def tensor_slice(shape, ranges):
    if not isinstance(ranges, list) or len(ranges) != len(shape):
        raise ValueError("slice must cover every axis")
    result = []
    for size, bounds in zip(shape, ranges):
        if not isinstance(bounds, list) or len(bounds) != 2 or any(type(i) is not int for i in bounds) or not 0 <= bounds[0] < bounds[1] <= size:
            raise ValueError("slice must be nonempty, in bounds and step one")
        result.append(slice(*bounds))
    return tuple(result)


def publish_directory(staging, destination):
    """Atomic no-replace publication on the supported Linux platform."""
    import ctypes
    import errno
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise ValueError("Linux renameat2 is required for atomic no-overwrite publication")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(staging), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise ValueError("destination appeared during conversion")
        raise OSError(code, os.strerror(code))


def convert(base, recipe, destination, adapter_paths=()):
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be a JSON object")
    base, destination = Path(base).resolve(), Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(base) or any(destination.is_relative_to(Path(p).resolve()) for p in adapter_paths):
        raise ValueError("destination must be a new directory outside the inputs")
    report = inspect_model(base, full_hash=True)
    reject_packed_source(report)
    if report.get("native_loading"):
        raise ValueError("NVFP4 native checkpoints are loading-only compatibility; use the original export, not the MX converter")
    if report["adapter_config"] is not None or report["unmerged_adapter_tensors"]:
        raise ValueError("base must be a base/merged checkpoint; pass adapters separately")
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    adapter_hashes = [adapter_fingerprint(p) for p in adapter_paths]
    if recipe.get("base_fingerprint") != report["fingerprint"] or recipe.get("adapter_fingerprints") != adapter_hashes:
        raise ValueError("recipe does not bind the exact base and adapter contents")
    tensors = report["tensors"]
    adapters = [inventory(p) for p in adapter_paths]
    validate_recipe(recipe, tensors, adapters)
    def read(root, items, name):
        with safe_open(str(Path(root) / items[name]["file"]), framework="pt", device="cpu") as f:
            return f.get_tensor(name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".budian-convert-", dir=destination.parent))
    try:
        outputs, errors, total_bytes = {}, {}, 0
        for index, (name, spec) in enumerate(recipe["tensors"].items()):
            target = spec["target"]
            if target == "drop":
                continue
            value = read(base, tensors, name)
            original_shape = tuple(value.shape)
            if spec.get("dequant"):
                value = dequantize_source(value, spec["dequant"], lambda n: read(base, tensors, n))
            elif tensors[name]["dtype"].startswith("F8_") or tensors[name]["dtype"] == "F4":
                raise ValueError(f"low-precision source needs explicit supported dequantization: {name}")
            elif name.endswith(".weight") and not value.is_floating_point():
                # Packed MXFP4 bytes are not ordinary integer-valued weights.
                # Removing the source quantization config while preserving or
                # casting these bytes would silently corrupt a checkpoint.
                raise ValueError(f"integer weight storage needs explicit supported dequantization: {name}")
            if spec.get("replacement"):
                replacement = spec["replacement"]
                i = replacement["adapter"]
                value = read(adapter_paths[i], adapters[i], replacement["tensor"])
                if tuple(value.shape) != original_shape:
                    raise ValueError("modules_to_save replacement shape mismatch")
            for update in spec.get("updates", []):
                i = update["adapter"]
                a = transform(read(adapter_paths[i], adapters[i], update["a"]), update.get("a_transform", []))
                b = transform(read(adapter_paths[i], adapters[i], update["b"]), update.get("b_transform", []))
                magnitude = read(adapter_paths[i], adapters[i], update["magnitude"]) if update.get("magnitude") else None
                if "slice" in update:
                    selection = tensor_slice(value.shape, update["slice"])
                    merged = merge_update(value[selection], a, b, update, magnitude)
                    value = value.float().clone()
                    value[selection] = merged
                else:
                    value = merge_update(value, a, b, update, magnitude)
            output = spec.get("output", name)
            converted = {}
            if target in {"MXFP4", "MXFP8"}:
                quantized, scales = quantize_mx(value, target)
                reconstructed = dequantize_mx(quantized, scales, target)
                errors[name] = roundtrip_error(value, reconstructed)
                converted = {output: quantized, output[:-7] + ".weight_scale": scales}
            else:
                converted[output] = value.to({"BF16": torch.bfloat16, "F32": torch.float32}.get(target, value.dtype)).contiguous()
            if any(v.is_floating_point() and not torch.isfinite(v.float()).all() for v in converted.values()):
                raise ValueError(f"nonfinite output: {name}")
            shard = f"model-{index + 1:06d}.safetensors"
            save_file(converted, str(staging / shard))
            for key, tensor in converted.items():
                outputs[key] = shard
                total_bytes += tensor.numel() * tensor.element_size()
        if not outputs:
            raise ValueError("recipe produced no weights")
        config = json.loads((base / "config.json").read_text())
        for sub in (config, config.get("text_config", {})):
            sub.pop("quantization_config", None)
        if recipe.get("runtime_groups"):
            config["quantization_config"] = {"quant_method": "budian_mx", "schema": 1,
                                             "runtime_groups": recipe["runtime_groups"]}
        # Refuse residual FP8/preserved scales under a replaced loader configuration.
        for path in staging.glob("*.safetensors"):
            for name, item in headers(path).items():
                if "F8_" in item["dtype"] and name not in {w for g in recipe.get("runtime_groups", {}).values() for w in g["weights"]}:
                    raise ValueError("unmapped residual FP8 tensor; convert it with its real scales")
        (staging / "config.json").write_text(json.dumps(config, indent=2))
        (staging / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": outputs}, indent=2))
        # Copy tokenizer/template/processor configuration, never executable model code or stale quant configs.
        for path in base.iterdir():
            named_data = path.name.startswith(("tokenizer", "vocab", "merges", "special_tokens", "added_tokens", "chat_template", "preprocessor", "processor", "generation_config")) and path.suffix in {".json", ".txt"}
            if path.is_file() and (named_data or path.suffix in {".model", ".tiktoken", ".jinja"}):
                shutil.copyfile(path, staging / path.name)
        manifest = {"schema": 1, "base_fingerprint": report["fingerprint"], "adapter_fingerprints": adapter_hashes,
                    "recipe": recipe, "roundtrip_error": errors, "quality_status": "not_evaluated",
                    "kernel_status": "not_executed", "files": {p.name: digest(p) for p in staging.iterdir() if p.is_file()}}
        (staging / "budian-conversion.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        inspect_model(staging, full_hash=True)
        if inspect_model(base, full_hash=True)["fingerprint"] != report["fingerprint"] or [adapter_fingerprint(p) for p in adapter_paths] != adapter_hashes:
            raise ValueError("source artifacts changed during conversion")
        # A failed conversion never exposes a partial checkpoint as the destination.
        publish_directory(staging, destination)
        return {"path": str(destination), "tensors": len(outputs), "manifest": str(destination / "budian-conversion.json"),
                "quality_status": "not_evaluated", "kernel_status": "not_executed"}
    finally:
        if staging.exists():
            shutil.rmtree(staging)

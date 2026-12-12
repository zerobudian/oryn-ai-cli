"""Inspect actual safetensors headers without allocating tensors or executing model code."""
import hashlib
import json
import math
from pathlib import Path
import re
import struct


def json_object(data):
    """Model metadata must be unambiguous JSON, including safetensors headers."""
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate JSON key in model metadata")
            value[key] = item
        return value
    def constant(value):
        raise ValueError("nonfinite JSON constant in model metadata")
    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("nonfinite JSON number in model metadata")
        return result
    try:
        value = json.loads(data, object_pairs_hook=pairs, parse_constant=constant, parse_float=finite_float)
    except RecursionError as exc:
        raise ValueError("model metadata nesting exceeds parser limits") from exc
    if not isinstance(value, dict):
        raise ValueError("model metadata must be a JSON object")
    return value


def native_loading(directory, config=None):
    """Recognize declared native 4-bit exports; never infer from tensor names."""
    if not str(directory).strip():
        return None
    root = Path(directory)
    if config is None:
        path = root / "config.json"
        if not path.is_file():
            return None
        config = json_object(path.read_text())
    quant = config.get("quantization_config")
    if quant is None:
        text = config.get("text_config", {})
        quant = text.get("quantization_config") if isinstance(text, dict) else None
    if quant is None:
        quant = config.get("compression_config")
    embedded = quant is not None
    source = "config.json"
    method = quant.get("quant_method") if isinstance(quant, dict) else None
    method = method.lower() if isinstance(method, str) else None
    embedded_recipe = quant.get("quantization", quant) if isinstance(quant, dict) else {}
    mixed = (isinstance(method, str) and method.startswith("modelopt") and
             isinstance(embedded_recipe, dict) and
             (method == "modelopt_mixed" or str(embedded_recipe.get("quant_algo", "")).upper() == "MIXED_PRECISION"))
    # Legacy ModelOpt exports keep the recipe only in this sidecar. A mixed
    # embedded config may also delegate its per-layer map to the sidecar.
    sidecar = root / "hf_quant_config.json"
    if sidecar.is_file() and (not embedded or mixed and "quantized_layers" not in embedded_recipe):
        candidate = json_object(sidecar.read_text())
        producer = candidate.get("producer")
        if isinstance(producer, dict) and producer.get("name") == "modelopt":
            quant, method, source = candidate, "modelopt", sidecar.name
    if not isinstance(quant, dict):
        return None
    recipe = quant.get("quantization", quant)
    if not isinstance(recipe, dict):
        return None
    algo = recipe.get("quant_algo")
    algo = algo.upper() if isinstance(algo, str) else None
    mixed = bool(isinstance(method, str) and method.startswith('modelopt')
                 and (method == 'modelopt_mixed' or algo == 'MIXED_PRECISION'))
    from . import int4  # lazy: int4 reuses json_object from this module
    if not int4.is_qwen4(config):
        # Original behaviour for non-Qwen4 checkpoints: only NVFP4 exports that
        # need an explicit native loader are reported.
        loader = None
        if isinstance(method, str) and method.startswith("modelopt"):
            if algo in {"NVFP4", "W4A16_NVFP4"}:
                loader = "modelopt_fp4"
            elif algo == "MIXED_PRECISION":
                layers = recipe.get("quantized_layers")
                if isinstance(layers, dict) and any(isinstance(v, dict) and
                        isinstance(v.get("quant_algo"), str) and v["quant_algo"].upper() in {"NVFP4", "W4A16_NVFP4"}
                        for v in layers.values()):
                    loader = "modelopt_mixed"
        elif method == "compressed-tensors":
            if quant.get("format") == "nvfp4-pack-quantized":
                loader = "compressed-tensors"
            groups = quant.get("config_groups", {})
            for group in groups.values() if isinstance(groups, dict) else ():
                weight = group.get("weights") if isinstance(group, dict) else None
                if isinstance(weight, dict) and all(weight.get(k) == v for k, v in {
                        "type": "float", "num_bits": 4, "strategy": "tensor_group",
                        "group_size": 16, "symmetric": True}.items()):
                    loader = "compressed-tensors"
                    break
        if loader is None:
            return None
        return {"format": "NVFP4", "loader": loader, "source": source,
                "explicit_loader_required": not embedded,
                "validation_scope": "excluded", "status": "reserved_unverified"}
    # Qwen4: classify the declared layout and expose the checkpoint facts the
    # MX/INT4 converters and preflight must not guess (PLE dtype, MTP/expert
    # tensor families).  Only 4-bit layouts reach a native loader here; 8-bit
    # declarations stay engine-native and return None like before.
    # A ModelOpt sidecar wraps the recipe in ``quantization``; classify the
    # unwrapped recipe while keeping the declared producer method.
    classification = quant
    if isinstance(recipe, dict) and recipe is not quant:
        classification = dict(recipe)
        if "config_groups" in quant:
            classification["config_groups"] = quant["config_groups"]
        if method:
            classification["quant_method"] = method
    classified = int4.classify(classification)
    if classified is None and mixed:
        # A sidecar-only mixed export needs the loader hint even though its
        # global recipe is MIXED_PRECISION. Accept it only when the per-layer
        # declarations cover all routed experts with NVFP4 consistently.
        from .model_profile import resolve as resolve_profile
        from .optimization import _mixed_modelopt_expert_format
        profile = resolve_profile(config)
        if profile is not None and _mixed_modelopt_expert_format(root, profile) == 'NVFP4':
            classified = {'format': 'NVFP4', 'activation_bits': 4}
    details = {"source": source, "ple_embedding_dtype": int4.ple_embedding_dtype(config),
               "qwen4_modules": int4.module_summary(quant), "pending_verification": True,
               "validation_scope": "excluded"}
    if classified is None or classified["format"] not in ("NVFP4", "MXFP4", "W4A16"):
        rejected = {"format": classified["format"] if classified else (algo or (method or "unknown").upper()),
                    "loader": None, "explicit_loader_required": False, "supported": False,
                    "reason": ("qwen4_exp_has_no_awq_gptq_adapter" if method in ("awq", "gptq")
                               else "qwen4_4bit_layout_not_natively_loadable"),
                    "status": "rejected"}
        rejected.update(details)
        return rejected
    fmt = classified["format"]
    loader = None
    if fmt == "NVFP4" and isinstance(method, str) and method.startswith("modelopt"):
        loader = "modelopt_mixed" if mixed else "modelopt_fp4"
    elif fmt == "NVFP4" and method == "compressed-tensors":
        loader = "compressed-tensors"
    accepted = {"format": fmt, "loader": loader,
                "activation_bits": classified['activation_bits'],
                "explicit_loader_required": loader is not None and not embedded,
                "supported": True, "reason": "declared_native_format_pending_gpu_validation",
                "status": "reserved_unverified"}
    accepted.update(details)
    return accepted


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def headers(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        first = f.read(8)
        if len(first) != 8:
            raise ValueError(f"truncated safetensors: {path.name}")
        n = struct.unpack("<Q", first)[0]
        if n > min(128 * 1024 * 1024, size - 8):
            raise ValueError(f"invalid safetensors header: {path.name}")
        header = json_object(f.read(n))
    ranges = []
    widths = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
              "F8_E4M3FN": 1, "F8_E4M3FNUZ": 1, "F8_E5M2FNUZ": 1, "F8_E8M0": 1,
              "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
              "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8, "C64": 8}
    for name, item in header.items():
        if name == "__metadata__":
            if not isinstance(item, dict) or any(not isinstance(v, str) for v in item.values()):
                raise ValueError("safetensors metadata must map strings to strings")
            continue
        if not isinstance(item, dict) or not all(k in item for k in ("shape", "dtype", "data_offsets")):
            raise ValueError(f"invalid tensor descriptor: {name}")
        shape = item["shape"]
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"invalid shape: {name}")
        offsets = item["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets) or not isinstance(item["dtype"], str):
            raise ValueError(f"invalid tensor offsets/dtype: {name}")
        start, end = offsets
        if not 0 <= start <= end <= size - n - 8:
            raise ValueError(f"invalid tensor offsets: {name}")
        if item["dtype"] not in widths and item["dtype"] != "F4":
            raise ValueError(f"unsupported safetensors dtype: {item['dtype']}")
        count = 1
        for d in shape:
            count *= d
        bits = 4 if item["dtype"] == "F4" else 8 * widths[item["dtype"]]
        if count * bits != (end - start) * 8:
            raise ValueError(f"tensor byte size mismatch: {name}")
        ranges.append((start, end))
    previous = 0
    for start, end in sorted(ranges):
        if start != previous:
            raise ValueError(f"overlapping or gapped tensors: {path.name}")
        previous = end
    if previous != size - n - 8:
        raise ValueError(f"incomplete tensor data: {path.name}")
    return {k: v for k, v in header.items() if k != "__metadata__"}


def role(name):
    # Suggestions only. User supplied mapping and actual structure decide policy.
    if re.search(r"(?:mtp|nextn|enorm|hnorm|eh_proj)", name, re.I):
        return "mtp", "independent_validation"
    # Qwen4-family tensors: the vision tower and the linear-attention layers do
    # not necessarily carry q_proj-style suffixes, so classify them before the
    # generic norm/attention rules.
    if re.search(r"(?:^|[._])(?:visual|vision)(?=[._]|$)", name, re.I):
        return "vision_encoder", "BF16_or_FP8"
    if re.search(r"(?:^|[._])linear_(?:attn|attention)(?:[._]|$)", name, re.I):
        return "attention", "MXFP8_or_BF16"
    if re.search(r"(?:^|[._])indexer(?:[._]|$)", name, re.I):
        return "attention", "MXFP8_or_BF16"
    if re.search(r"(?:^|[._])ngram|(?:^|[._])ple(?:[._]|$)", name, re.I):
        return "embedding_or_head", "undecided"
    if re.search(r"(?:router|norm|\.gate\.)", name):
        return "sensitive", "BF16"
    if re.search(r"(?:q_proj|k_proj|v_proj|o_proj|qkv_proj|self_attn)", name):
        return "attention", "MXFP8_or_BF16"
    if re.search(r"(?:\.experts\.|\.experts$)", name):
        return "routed_expert_candidate", "MXFP4_candidate"
    if "shared_expert" in name or "mlp" in name:
        return "non_routed_ffn_candidate", "MXFP8_or_BF16"
    if "embed" in name or "lm_head" in name:
        return "embedding_or_head", "undecided"
    return "unclassified", "manual_review"


def inspect_model(directory, full_hash=False, *, include_fingerprint=True):
    if full_hash and not include_fingerprint:
        raise ValueError('full hashing requires a fingerprint')
    if not str(directory).strip():
        raise ValueError("model URL/path is not configured; training is not complete and no default model is substituted")
    root = Path(directory).resolve()
    config_file = root / "config.json"
    if not config_file.is_file():
        raise ValueError(f"missing model config.json: {root}")
    config = json_object(config_file.read_text())
    if not isinstance(config.get("text_config", config), dict):
        raise ValueError("config and text_config must be JSON objects")
    for sub in (config, config.get("text_config", {})):
        if sub.get("quantization_config") is not None and not isinstance(sub["quantization_config"], dict):
            raise ValueError("quantization_config must be an object or null")
        for key in ("max_position_embeddings", "num_hidden_layers", "num_key_value_heads", "num_attention_heads", "hidden_size", "head_dim"):
            if sub.get(key) is not None and (type(sub[key]) is not int or sub[key] < 1):
                raise ValueError(f"model {key} must be a positive integer")
    adapter = root / "adapter_config.json"
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise ValueError("no safetensors found; pickle/bin weights are not inspected or executed")
    tensors, manifest = {}, {}
    for path in files:
        for name, item in headers(path).items():
            if name in tensors:
                raise ValueError(f"duplicate tensor name: {name}")
            group, target = role(name)
            tensors[name] = dict(item, file=path.name, role_candidate=group,
                                 target_candidate=target, kernel_status="unverified")
        manifest[path.name] = {"bytes": path.stat().st_size}
        if full_hash:
            manifest[path.name]["sha256"] = digest(path)
    index_file = root / "model.safetensors.index.json"
    if index_file.exists():
        weight_map = json_object(index_file.read_text()).get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("invalid safetensors weight_map")
        if set(weight_map) != set(tensors) or any(tensors[k]["file"] != v for k, v in weight_map.items()):
            raise ValueError("safetensors index does not match actual shard tensors")
    text_config = config.get("text_config", config)
    artifact = {"files": manifest}
    fingerprint = None
    if include_fingerprint:
        artifact["config_sha256"] = digest(config_file)
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix in {".json", ".model", ".txt", ".tiktoken", ".jinja", ".py"}:
                artifact[path.name] = digest(path)
        fingerprint = hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()
    return {
        "path": str(root), "fingerprint": fingerprint, "full_hash": full_hash,
        "architectures": config.get("architectures", []),
        "model_type": config.get("model_type"), "text_config": text_config,
        "ple_embedding_dtype": text_config.get("ple_embedding_dtype", config.get("ple_embedding_dtype")),
        "vision_config": config.get("vision_config"), "mtp_config": text_config.get("mtp"),
        "quantization_config": config.get("quantization_config", text_config.get("quantization_config")),
        "native_loading": native_loading(root, config),
        "adapter_config": json_object(adapter.read_text()) if adapter.exists() else None,
        "unmerged_adapter_tensors": [n for n in tensors if "lora_" in n.lower()],
        "weight_bytes": sum(x["bytes"] for x in manifest.values()),
        "artifact": artifact, "tensors": tensors,
        "warning": "role/target are candidates, not an approved precision map; header inspection cannot prove LoRA merge or MTP support",
    }


def audit_adapter(base_directory, adapter_directory):
    base = inspect_model(base_directory)
    root = Path(adapter_directory)
    adapter = json_object((root / "adapter_config.json").read_text())
    tensors = {}
    for path in sorted(root.glob("*.safetensors")):
        for name, value in headers(path).items():
            if name in tensors:
                raise ValueError(f"duplicate adapter tensor: {name}")
            tensors[name] = value
    if not tensors:
        raise ValueError("no adapter safetensors")
    matches = {}
    for name, item in tensors.items():
        module = re.split(r"\.lora_(?:A|B)(?:\.[^.]+)?\.weight$", name)[0]
        if module == name:
            matches[name] = {"status": "manual_mapping_required", "shape": item["shape"]}
            continue
        module = module.removeprefix("base_model.model.")
        candidates = [k for k in base["tensors"] if k == module + ".weight" or k.endswith("." + module + ".weight")]
        matches[name] = {"shape": item["shape"], "base_candidates": candidates,
                         "status": "unique_name_match_only" if len(candidates) == 1 else "manual_mapping_required"}
    return {"target_modules": adapter.get("target_modules"), "rank": adapter.get("r"),
            "alpha": adapter.get("lora_alpha"), "use_dora": adapter.get("use_dora", False),
            "use_rslora": adapter.get("use_rslora", False), "modules_to_save": adapter.get("modules_to_save"),
            "base_model_reference": adapter.get("base_model_name_or_path"),
            "adapter_config_sha256": digest(root / "adapter_config.json"), "tensor_mapping": matches,
            "warning": "name matches do not prove merge correctness; verify rank patterns, transposition, fused projections, expert axes, modules_to_save, DoRA and MTP explicitly"}

"""Declared 4-bit/FP4 quantization metadata, not a weight conversion or kernel guarantee.

Two different questions live here:

* what a checkpoint *declares* (``declared`` / ``checkpoint``) — recognized from
  ``quantization_config`` / ``compression_config`` metadata only, never from
  tensor names or parameter counts;
* which hardware/engine route a declared format *could* take for the Qwen4
  target (``four_bit_route`` / ``route``) — a code-fact calculation that always
  carries ``pending_verification=True`` because this repository has no GPU to
  prove loading, kernels or quality.

Evidence: ``docs/qwen4-quantization.md`` (vLLM snapshot ``1c6a23c``).  In
particular online INT4 is ROCm-only (``online/int4.py:192-198``), Qwen4Exp has
no AWQ/GPTQ adapter, Ada 4-bit only reaches Marlin W4A16, sm120 FP4 needs
``--moe-backend b12x`` (TP=1, no expert parallel, FP8 KV), and SM90/SM100 FP4
needs explicit MegaMoE with SM90 limited to MXFP4/block-FP8.
"""
import json
from pathlib import Path

from .model import json_object

QWEN4_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
FOUR_BIT_FORMATS = ("INT4", "W4A16", "W4A4", "NVFP4", "MXFP4", "FP4")
EIGHT_BIT_FORMATS = ("W8A8", "W8A16", "FP8_BLOCK", "FP8")
# Checkpoint-packed formats that vLLM's native loaders / ModelOpt handle; the
# rest are declarations we must not present as loadable.
_NATIVE_CHECKPOINT_FORMATS = ("NVFP4", "MXFP4", "W4A16", "W8A8", "FP8_BLOCK")
_ONLINE_INT4_METHODS = {"int4", "int4_per_group_32", "online_int4", "online-int4"}
_QWEN4_MODULE_MARKERS = (
    ("experts", ("mlp.experts", ".experts.")),
    ("shared_expert", ("shared_expert",)),
    ("ple", (".ple.", "ple.")),
    ("ngram", ("ngram",)),
    ("mtp", ("mtp.", ".mtp.")),
    ("linear_attn", ("linear_attn",)),
    ("attention", ("self_attn", "qsa")),
    ("vision", ("visual.", "vision.")),
    ("embedding", ("embed_tokens",)),
)


def _text_config(config):
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def _model_type(config):
    text = _text_config(config)
    return config.get("model_type") or text.get("model_type") or ""


def is_qwen4(config):
    """Whether a parsed checkpoint config declares a Qwen4 family."""
    return _model_type(config) in QWEN4_MODEL_TYPES


def quantization(config):
    """Declared quantization object from config.json or text_config/compression sidecar."""
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        text = config.get("text_config")
        if isinstance(text, dict):
            quant = text.get("quantization_config")
    if not isinstance(quant, dict):
        quant = config.get("compression_config")
    return quant if isinstance(quant, dict) else None


def _method(quant):
    value = quant.get("quant_method")
    return value.lower() if isinstance(value, str) else None


def _recipe(quant):
    for key in ("quantization", "compression_config"):
        value = quant.get(key)
        if isinstance(value, dict):
            return value
    return quant


def _components(quant):
    """Weight/activation bit width, strategy and group size from a quant config."""
    recipe = _recipe(quant)
    algo = recipe.get("quant_algo")
    algo = algo.upper() if isinstance(algo, str) else None
    if algo:
        bits = 4 if "4" in algo else (8 if "8" in algo else None)
        # NVFP4 alone describes the recipe, not the arithmetic selected by a
        # mixed-precision per-layer dispatcher or a particular kernel.
        activation_bits = (16 if 'W4A16' in algo else 8 if 'W4A8' in algo else
                           4 if algo == 'NVFP4' else None)
        # ModelOptNvFp4Config treats all-null activation groups as W4A16
        # even when the global algorithm says NVFP4. Mixed widths cannot
        # establish a uniform W4A4 route.
        groups = quant.get("config_groups", recipe.get("config_groups"))
        if algo == "NVFP4" and groups:
            widths = set()
            for group in groups.values() if isinstance(groups, dict) else ():
                if not isinstance(group, dict):
                    widths.add(None)
                    continue
                act = group.get("input_activations")
                if act is None:
                    widths.add(16)
                elif (isinstance(act, dict) and act.get("type") == "float"
                      and type(act.get("num_bits")) is int):
                    widths.add(act["num_bits"])
                else:
                    widths.add(None)
            activation_bits = next(iter(widths)) if len(widths) == 1 else None
        return {"quant_algo": algo, "bits": bits, "strategy": None, "group_size": None,
                "activation_bits": activation_bits,
                "format": str(recipe.get("quant_format") or quant.get("format") or "")}
    groups = quant.get("config_groups")
    weights = None
    selected_groups = []
    strategy = group_size = None
    if isinstance(groups, dict):
        for group in groups.values():
            if not isinstance(group, dict):
                continue
            candidate = group.get("weights")
            if not isinstance(candidate, dict):
                continue
            if weights is None or (weights.get("num_bits") != 4 and candidate.get("num_bits") == 4):
                weights = candidate
                selected_groups = [group]
                strategy = candidate.get("strategy")
                group_size = candidate.get("group_size")
            elif candidate.get("num_bits") == weights.get("num_bits"):
                selected_groups.append(group)
                if (candidate.get("strategy"), candidate.get("group_size")) != (strategy, group_size):
                    strategy = group_size = None
    bits = weights.get("num_bits") if isinstance(weights, dict) else None
    # Pair activations with the selected weight group. Combining the weights
    # from one group with another group's activations invents a nonexistent
    # quantization route for mixed-precision checkpoints.
    activation_widths = set()
    activation_types = set()
    weight_types = set()
    for group in selected_groups:
        activations = group.get("input_activations")
        width = 16 if activations is None else (
            activations.get("num_bits") if isinstance(activations, dict) else None)
        activation_widths.add(width if type(width) is int else None)
        activation_kind = activations.get("type") if isinstance(activations, dict) else None
        activation_types.add(activation_kind if isinstance(activation_kind, str) else None)
        kind = group["weights"].get("type")
        weight_types.add(kind if isinstance(kind, str) else None)
    activation_bits = next(iter(activation_widths)) if len(activation_widths) == 1 else None
    activation_type = next(iter(activation_types)) if len(activation_types) == 1 else None
    weight_type = next(iter(weight_types)) if len(weight_types) == 1 else None
    return {"quant_algo": None, "bits": bits if type(bits) is int else None,
            "strategy": strategy, "group_size": group_size if type(group_size) is int else None,
            "activation_bits": activation_bits if type(activation_bits) is int else None,
            "activation_type": activation_type,
            "weight_type": weight_type,
            "format": str(quant.get("format") or "")}


def _classify_compressed_tensors(quant, components):
    fmt = components["format"].lower()
    bits = components["bits"]
    group_size = components["group_size"]
    strategy = components["strategy"]
    weight_type = components.get("weight_type")
    if weight_type == "float" and ("nvfp4" in fmt or (bits == 4 and group_size == 16 and strategy == "tensor_group")):
        return "NVFP4"
    if weight_type == "float" and ("mxfp4" in fmt or (bits == 4 and group_size == 32 and strategy == "tensor_group")):
        return "MXFP4"
    if bits == 4:
        # A 4-bit weight group without an activation declaration is W4A16; an
        # explicitly 8-bit activation pair is W4A8 and NOT a 4-bit route.
        if components["activation_bits"] == 16:
            return "W4A16"
        if components["activation_bits"] == 8:
            return "W4A8"
        if (components["activation_bits"] == 4 and components.get("weight_type") == "int"
                and components.get("activation_type") == "int"):
            return "W4A4"
        return None
    if bits == 8:
        if components["activation_bits"] == 8:
            return "W8A8"
        if "block" in fmt or strategy == "block":
            return "FP8_BLOCK"
        return "W8A16"
    return None


def _classify(quant):
    """Format classification for a quantization config object, or ``None``."""
    if not isinstance(quant, dict):
        return None
    method = _method(quant)
    components = _components(quant)
    algo = components["quant_algo"] or ""
    fmt = None
    if method in ("awq", "gptq"):
        bits = quant.get("bits")
        if type(bits) is int and bits == 4:
            fmt = "INT4" if method in ("awq", "gptq") else None
    elif method == "compressed-tensors" or (method is None and components["format"]):
        fmt = _classify_compressed_tensors(quant, components)
    elif isinstance(method, str) and method.startswith("modelopt"):
        if "NVFP4" in algo or algo in ("FP4", "W4A16_FP4"):
            fmt = "NVFP4"
        elif "MXFP4" in algo:
            fmt = "MXFP4"
        elif "W4A16" in algo:
            fmt = "W4A16"
        elif "MXFP8" in algo or "FP8" in algo:
            fmt = "FP8_BLOCK" if algo.endswith("BLOCK") else "FP8"
    elif method == "mxfp4":
        fmt = "MXFP4"
    elif method == "nvfp4":
        fmt = "NVFP4"
    elif method in _ONLINE_INT4_METHODS or (method == "online" and "int4" in str(quant).lower()):
        fmt = "INT4_ONLINE"
    elif method == "fp8":
        fmt = "FP8_BLOCK" if quant.get("weight_block_size") else "FP8"
    elif isinstance(method, str) and "compressed" in method:
        fmt = _classify_compressed_tensors(quant, components)
    if fmt is None:
        return None
    bits = 4 if fmt in ("INT4", "W4A16", "W4A4", "NVFP4", "MXFP4", "FP4", "INT4_ONLINE") else 8
    return {"format": fmt, "method": method or "unknown", "bits": bits,
            "group_size": components["group_size"], "strategy": components["strategy"],
            "activation_bits": (16 if method in ('awq', 'gptq') or fmt == 'W4A16'
                                else None if method == 'compressed-tensors' and fmt == 'NVFP4'
                                and components['activation_bits'] == 4 and components['activation_type'] != 'float'
                                else components['activation_bits']),
            "online": method == "online" or fmt == "INT4_ONLINE"}


def classify(quant):
    """Public classifier for one quantization config object (metadata only)."""
    return _classify(quant)


def declared(config):
    """Recognized declared quantization metadata for a parsed config, or ``None``.

    Unsupported/unrecognized layouts return ``None``: they must not be reported
    as a loadable 4-bit/FP8 route.
    """
    quant = quantization(config)
    if quant is None:
        return None
    classified = _classify(quant)
    if classified is None:
        return None
    result = {
        "format": classified["format"], "method": classified["method"],
        "bits": classified["bits"], "group_size": classified["group_size"],
        "activation_bits": classified["activation_bits"],
        "kernel_selection": "native_vllm_mixed_precision_dispatch",
        "verified": False,
        "note": "declared format only; vLLM must validate shapes, packing, scales, "
                "zero-points and kernel availability before loading",
    }
    return result


def checkpoint(directory):
    """Declared 4-bit checkpoint metadata, or ``None`` for anything else.

    Kept compatible with the Ada auto-profile gate: only a declared 4-bit weight
    format counts, so 8-bit/W8A8 declarations still fall back to ``portable``.
    """
    if not directory:
        return None
    path = Path(directory) / "config.json"
    if not path.is_file():
        return None
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("model config exceeds INT4 inspection limit")
    config = json_object(path.read_text())
    result = declared(config)
    if result is None or result["format"] not in FOUR_BIT_FORMATS + ("INT4_ONLINE",):
        return None
    return result


def ple_embedding_dtype(config):
    """Declared Qwen4 PLE/n-gram table storage dtype (``None`` when undeclared)."""
    text = _text_config(config)
    value = text.get("ple_embedding_dtype") or config.get("ple_embedding_dtype")
    if not isinstance(value, str) or not value:
        return None
    return value


def module_summary(quant):
    """Qwen4 module categories mentioned by a quantization recipe (metadata only)."""
    names = []
    recipe = _recipe(quant)
    layers = recipe.get("quantized_layers")
    if isinstance(layers, dict):
        names.extend(layers)
    groups = quant.get("config_groups")
    if isinstance(groups, dict):
        for group in groups.values():
            targets = group.get("targets") if isinstance(group, dict) else None
            if isinstance(targets, list):
                names.extend(str(target) for target in targets)
    found = set()
    for name in names:
        lowered = str(name).lower()
        for label, markers in _QWEN4_MODULE_MARKERS:
            if any(marker in lowered for marker in markers):
                found.add(label)
    return sorted(found)


def _capability_family(capability):
    capability = str(capability or "")
    if capability == "8.9":
        return "ada"
    if capability in ("9.0",):
        return "sm90"
    if capability in ("10.0", "10.1", "10.3"):
        return "sm100"
    if capability in ("12.0", "12.1"):
        return "sm120"
    return None


def _online_flags(metadata, kind):
    """Online-quantization argv fragment for a declared online route."""
    if not metadata.get("online"):
        return []
    if kind == "mxfp4":
        return ["--quantization", "online", "--quantization-config",
                json.dumps({"moe": {"weight": "mxfp4", "activation": None}}, sort_keys=True)]
    return ["--quantization", "online", "--quantization-config", json.dumps({"moe": kind}, sort_keys=True)]


def _route_result(supported, reason, flags=(), *, pending, route, fmt, capability):
    return {"supported": bool(supported), "reason": reason,
            "engine_flags": list(flags), "pending_verification": bool(pending),
            "route": route, "format": fmt, "capability": str(capability or "")}


def four_bit_route(metadata, capability, *, tensor_parallel_size=1, expert_parallel=False):
    """Advisory 4-bit/FP4 route for the Qwen4 target; never a verified claim.

    ``metadata`` is what :func:`declared`/``checkpoint`` returns (or ``None`` when
    the checkpoint declares no quantization).  ``capability`` is a CUDA compute
    capability string such as ``"8.9"``/``"12.0"``/``"10.0"``/``"9.0"``.

    Returns ``{supported, reason, engine_flags, pending_verification}`` plus
    ``route``/``format``/``capability`` for display.  Every ``supported=True``
    result keeps ``pending_verification=True``: no GPU run exists for the Qwen4
    combinations, so Oryn must not present them as validated.
    """
    family = _capability_family(capability)
    fmt = metadata.get("format") if isinstance(metadata, dict) else None
    method = str(metadata.get("method") or "").lower() if isinstance(metadata, dict) else ""
    if family is None:
        return _route_result(False, "capability_not_covered_by_route_matrix", pending=False,
                             route="unsupported", fmt=fmt, capability=capability)
    if fmt in (None, "", "BF16", "NONE"):
        return _route_result(False, "no_4bit_or_fp4_quantization_declared", pending=False,
                             route="bf16", fmt=fmt, capability=capability)
    if fmt == "INT4_ONLINE" or method in _ONLINE_INT4_METHODS:
        # Upstream online INT4 raises NotImplementedError on CUDA; it is not a
        # candidate to wait-and-verify, it is unavailable.
        return _route_result(False, "online_int4_requires_rocm", pending=False,
                             route="online_int4", fmt=fmt, capability=capability)
    if fmt in ("AWQ", "GPTQ") or method in ("awq", "gptq"):
        return _route_result(False, "qwen4_exp_has_no_awq_gptq_adapter", pending=True,
                             route="unsupported", fmt=fmt, capability=capability)
    if fmt == "W4A4":
        return _route_result(False, "qwen4_int4_w4a4_kernel_not_available_in_pinned_engine",
                             pending=True, route="unsupported", fmt=fmt, capability=capability)
    if fmt in EIGHT_BIT_FORMATS:
        # 8-bit fallback information only; not a 4-bit route.
        if family == "ada":
            return _route_result(True, "fp8_weights_pending_validation_on_ada",
                                 ["--kv-cache-dtype", "fp8"], pending=True,
                                 route="official_fp8", fmt=fmt, capability=capability)
        if family == "sm100":
            return _route_result(True, "fp8_weights_megamoe_requantized_mxfp8_pending",
                                 ["--moe-backend", "deep_gemm_mega_moe",
                                  "--kv-cache-dtype", "nvfp4"], pending=True,
                                 route="official_fp8", fmt=fmt, capability=capability)
        return _route_result(True, "fp8_weights_pending_validation", ["--kv-cache-dtype", "fp8"],
                             pending=True, route="official_fp8", fmt=fmt, capability=capability)
    if fmt not in FOUR_BIT_FORMATS:
        return _route_result(False, "unrecognized_quantization_format", pending=False,
                             route="unsupported", fmt=fmt, capability=capability)
    if family == "ada":
        if fmt == "MXFP4" and (metadata or {}).get("activation", "default") != "none":
            # MXFP4 defaults to FP4 activations; Ada has no such backend.  Only an
            # explicit activation:null can fall back to Marlin W4A16.
            return _route_result(False, "ada_has_no_mxfp4_activation_backend", pending=True,
                                 route="marlin_w4a16", fmt=fmt, capability=capability)
        flags = _online_flags(metadata, "mxfp4" if fmt == "MXFP4" else "nvfp4")
        flags += ["--kv-cache-dtype", "fp8"]
        return _route_result(True, "qwen4_4bit_marlin_w4a16_candidate_unverified", flags,
                             pending=True, route="marlin_w4a16", fmt=fmt, capability=capability)
    if family == "sm120":
        if fmt == "W4A16" and (metadata or {}).get("online"):
            pass
        if tensor_parallel_size != 1 or expert_parallel:
            return _route_result(False,
                                 "b12x_requires_tensor_parallel_one_without_expert_parallel",
                                 pending=False, route="b12x", fmt=fmt, capability=capability)
        if fmt == "NVFP4":
            flags = _online_flags(metadata, "nvfp4")
        elif fmt == "MXFP4":
            flags = _online_flags(metadata, "mxfp4")
        else:
            flags = []
        flags += ["--moe-backend", "b12x", "--kv-cache-dtype", "nvfp4" if fmt == "NVFP4" else "fp8"]
        return _route_result(True, "qwen4_b12x_w4a16_w4a8_candidate_unverified", flags,
                             pending=True, route="b12x", fmt=fmt, capability=capability)
    if family == "sm90":
        if fmt == "MXFP4":
            flags = _online_flags(metadata, "mxfp4")
            flags += ["--moe-backend", "deep_gemm_mega_moe", "--kv-cache-dtype", "fp8"]
            return _route_result(True, "qwen4_megamoe_mxfp4_candidate_unverified", flags,
                                 pending=True, route="mega_moe", fmt=fmt, capability=capability)
        if fmt == "NVFP4":
            return _route_result(False, "mega_moe_sm90_supports_mxfp4_and_block_fp8_only",
                                 pending=False, route="mega_moe", fmt=fmt, capability=capability)
        return _route_result(True, "qwen4_standard_fusedmoe_marlin_w4a16_candidate_unverified",
                             ["--kv-cache-dtype", "fp8"], pending=True,
                             route="standard_fusedmoe", fmt=fmt, capability=capability)
    # sm100
    if fmt == "NVFP4":
        flags = ["--kv-cache-dtype", "nvfp4"]
        return _route_result(True, "qwen4_nvfp4_native_auto_candidate_unverified", flags,
                             pending=True, route="nvfp4_auto", fmt=fmt, capability=capability)
    if fmt == "MXFP4":
        flags = _online_flags(metadata, "mxfp4")
        flags += ["--moe-backend", "deep_gemm_mega_moe", "--kv-cache-dtype", "nvfp4"]
        return _route_result(True, "qwen4_megamoe_mxfp4_candidate_unverified", flags,
                             pending=True, route="mega_moe", fmt=fmt, capability=capability)
    return _route_result(True, "qwen4_standard_fusedmoe_w4a16_candidate_unverified",
                         ["--kv-cache-dtype", "fp8"], pending=True,
                         route="standard_fusedmoe", fmt=fmt, capability=capability)


def route(directory, capability, **kwargs):
    """Convenience: declared metadata for ``directory`` plus :func:`four_bit_route`."""
    return four_bit_route(checkpoint(directory), capability, **kwargs)

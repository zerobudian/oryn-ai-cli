import csv
import importlib.metadata
import io
import json
import math
import os
import subprocess
import sys
from . import model_profile
from .optimization import (architecture, nvfp4_kv_supported, sm100_family,
                           QSA_NVFP4_KV_CAPABILITY_MAJORS, QSA_NVFP4_KV_HEAD_DIM)
from .modes import gpu_target


# The upstream Qwen4 serving recipe describes its native NVFP4 KV cache as
# about 1/3.6 of BF16 K/V bytes (https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B).
# That declared ratio drives the arithmetic below; it is not a measurement.
NVFP4_KV_BF16_RATIO = 3.6

# Host RAM that must remain free on top of the declared n-gram table (runtime,
# tokenizer and page cache); a warning, never a hard rejection.
HOST_NGRAM_RESERVE_BYTES = 4 * 2**30

_KV_BYTES_PER_ELEMENT = {
    "bfloat16": 2, "float16": 2, "half": 2,
    "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1,
    "float32": 4, "float": 4,
}

# Qwen4 recurrent state that the engine allocates from the same KV cache pool
# as attention KV blocks (docs/qwen4-hardware-matrix.md §1.3).  The conv state
# runs in the model dtype (BF16 under mamba_cache_dtype=auto), the SSM state
# follows the declared mamba_ssm_dtype (float32), and the PLE short_conv is a
# second replicated MambaSpec (8,192 channels x 9 window, num_spec=0).
HYBRID_CONV_ELEMENT_BYTES = 2
HYBRID_SSM_ELEMENT_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
QWEN4_PLE_SHORT_CONV_STATE_BYTES = 147_456
QWEN4_PLE_SHORT_CONV_CHANNELS = 8192


def host_memory():
    """Linux MemTotal/MemAvailable in bytes; ``None`` when not readable.

    Only declared kernel numbers are reported.  No cgroup limit is inferred:
    a container limit smaller than the cgroup value is a separate check.
    """
    try:
        values = {}
        with open("/proc/meminfo", encoding="ascii", errors="replace") as stream:
            for line in stream:
                name, _, rest = line.partition(":")
                if name in ("MemTotal", "MemAvailable"):
                    values[name] = int(rest.split()[0]) * 1024
        if not values:
            return None
        return {"total_bytes": values.get("MemTotal"), "available_bytes": values.get("MemAvailable")}
    except (OSError, ValueError, IndexError):
        return None


def host_ngram_requirement(profile, hardware, reserve_bytes=HOST_NGRAM_RESERVE_BYTES,
                           embedding_dtype=None):
    """Declared host n-gram table plus reserve, compared with detected RAM.

    The table size follows the *checkpoint's declared storage dtype*
    (``bfloat16`` when undeclared, ``fp8``/``nvfp4`` when the checkpoint
    declares a quantized embedding table): Qwen4 declares 20.48B elements, so
    BF16 is 40.96 GB, FP8 20.48 GB and NVFP4 11.52 GB.  The upstream recipe's
    engine-level byte figure is only a fallback when the profile does not
    declare its table geometry.  Returns ``None`` when neither is declared,
    which keeps legacy behaviour unchanged.
    """
    table = None
    if profile is not None:
        try:
            table = profile.ngram_host_bytes(embedding_dtype)
        except ValueError:
            table = None
    engine = getattr(profile, "engine", None) if profile is not None else None
    if table is None:
        ngram = engine.host_ngram_bytes if engine is not None else None
        if type(ngram) is not int or ngram <= 0:
            return None
        table = {"elements": None, "embedding_dtype": embedding_dtype,
                 "element_bytes": None, "host_bytes": int(ngram),
                 "source": "engine_recipe_fallback",
                 "scope": ("upstream recipe host table size; the checkpoint does not "
                           "declare its own table geometry/dtype")}
    memory = (hardware or {}).get("host_memory")
    available = total = None
    if isinstance(memory, dict):
        available, total = memory.get("available_bytes"), memory.get("total_bytes")
    required = table["host_bytes"] + int(reserve_bytes)
    return {**table, "host_ngram_bytes": table["host_bytes"], "reserve_bytes": int(reserve_bytes),
            "required_bytes": required, "available_bytes": available, "total_bytes": total,
            # Only an actual shortfall is a warning; a table that merely comes
            # close to the total is expected on an 80 GB host and is fine.
            "below_requirement": None if type(available) is not int else available < required}


def _mtp_state_steps(profile, config):
    """Speculative tokens that widen the recurrent conv state, or 0 when off."""
    if config is not None and getattr(config, "mtp_enabled", None) is False:
        return 0
    draft = getattr(config, "mtp_draft_tokens", None) if config is not None else None
    if type(draft) is int and draft > 0:
        return draft
    engine = getattr(profile, "engine", None)
    speculative = engine.speculative if engine is not None else None
    if isinstance(speculative, dict):
        value = speculative.get("num_speculative_tokens", 0)
        if type(value) is int and value > 0:
            return value
    return 0


def linear_state_accounting(profile, config=None):
    """Per-sequence recurrent state that shares the KV cache pool.

    Qwen4's hybrid KV manager allocates the GDN (conv + recurrent) state and
    the PLE short_conv state from the same ``available_kv_cache_memory`` as
    the attention KV blocks (``MambaSpec``,
    ``vllm/v1/kv_cache_interface.py:549-575``; two specs in
    ``vllm/models/qwen4_exp/nvidia/model.py:1008-1022``).  Per-sequence sizes
    follow ``docs/qwen4-hardware-matrix.md`` §1.3: the conv state runs in the
    model dtype (BF16 under ``mamba_cache_dtype=auto``), the SSM state follows
    the declared ``mamba_ssm_dtype`` (float32), and the PLE short_conv is a
    second replicated MambaSpec (8,192 channels x 9 window at ``num_spec=0``).
    Every speculative token adds three conv columns; the caller must subtract
    the result once per concurrency slot.  Returns ``None`` when the
    checkpoint does not declare linear-attention fields.
    """
    estimate = profile.linear_state_estimate()
    if estimate is None:
        return None
    declared = profile.linear_attention or {}
    layers = estimate["linear_attention_layers"]
    conv_element_bytes = HYBRID_CONV_ELEMENT_BYTES
    ssm_element_bytes = HYBRID_SSM_ELEMENT_BYTES.get(declared.get("mamba_ssm_dtype", "float32"), 4)
    gdn_bytes = layers * (estimate["conv_elements_per_layer"] * conv_element_bytes +
                          estimate["recurrent_elements_per_layer"] * ssm_element_bytes)
    qwen4 = (model_profile.is_qwen4(profile.model_type) or
             model_profile.is_qwen4(profile.text_model_type))
    kernel = declared.get("linear_conv_kernel_dim")
    conv_channels = (estimate["conv_elements_per_layer"] // (kernel - 1)
                     if type(kernel) is int and kernel > 1 else 0)
    ple_bytes = QWEN4_PLE_SHORT_CONV_STATE_BYTES if (qwen4 and profile.ple_layers) else 0
    steps = _mtp_state_steps(profile, config)
    conv_per_step = layers * conv_channels * conv_element_bytes
    if ple_bytes:
        conv_per_step += QWEN4_PLE_SHORT_CONV_CHANNELS * conv_element_bytes
    mtp_bytes = conv_per_step * steps
    return {"bytes_per_sequence": gdn_bytes + ple_bytes + mtp_bytes,
            "gdn_bytes": gdn_bytes,
            "ple_short_conv_bytes": ple_bytes,
            "mtp_speculative_tokens": steps,
            "mtp_state_bytes": mtp_bytes,
            "conv_element_bytes": conv_element_bytes,
            "ssm_element_bytes": ssm_element_bytes,
            "scope": ("estimate from declared GDN fields plus the Qwen4 PLE short_conv "
                      "MambaSpec; this recurrent state shares the KV cache pool; engine "
                      "layout/padding may differ")}


def _capability_major(capability):
    major = str(capability).split(".", 1)[0]
    return int(major) if major.isdigit() else None


def _nvfp4_kv_policy(profile, hardware):
    """QSA's real NVFP4 KV gate plus Oryn's stricter default-selection policy.

    The engine condition mirrors ``qsa.py:443-451``: ``head_dim == 256`` and
    capability major in (8, 9, 10).  Ada/SM89 is therefore *engine-supported*
    (QAT checkpoint required, unverified) while SM120 is rejected outright.
    Oryn's own default only selects NVFP4 KV on the SM100 family; the two
    facts are reported separately in ``policy`` and as distinct warnings.
    """
    capabilities = [str(gpu.get("compute_capability")) for gpu in hardware.get("gpus", [])
                    if gpu.get("compute_capability") is not None]
    majors = [_capability_major(capability) for capability in capabilities]
    head_dim = getattr(profile, "head_dim", None)
    policy = {"engine_gate": {"capability_majors": list(QSA_NVFP4_KV_CAPABILITY_MAJORS),
                              "head_dim": QSA_NVFP4_KV_HEAD_DIM},
              "head_dim": head_dim,
              "detected_compute_capabilities": capabilities,
              "oryn_default": "nvfp4_selected_only_on_sm100_family",
              "qat_required": True, "verification": "pending_verification"}
    tokens = []
    if not capabilities:
        policy.update(engine_supported=None, hardware="not_detected")
        return policy, tokens
    supported = nvfp4_kv_supported(capabilities, head_dim)
    policy["engine_supported"] = supported
    if not supported:
        if 12 in majors:
            reason = "qsa_nvfp4_kv_unsupported_on_sm120"
        else:
            reason = "qsa_nvfp4_kv_unsupported_on_detected_hardware"
        policy.update(reason=reason, oryn_default_selected=False,
                      note=("Qwen4 QSA rejects NVFP4 KV unless head_dim==256 and the "
                            "capability major is 8, 9 or 10"))
        tokens.append(reason)
        return policy, tokens
    sm100 = all(major == 10 for major in majors)
    policy["oryn_default_selected"] = sm100
    if not sm100:
        reason = "nvfp4_kv_engine_supported_not_oryn_default_outside_sm100"
        policy.update(reason=reason, note=(
            "QSA accepts NVFP4 KV on Ada/Hopper (major 8/9) but only SM100 has "
            "native FP4 tensor cores; it needs a QAT NVFP4 checkpoint and is not "
            "verified on this hardware. Oryn's default keeps FP8 KV outside SM100"))
        tokens.append(reason)
    return policy, tokens


def detect():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,compute_cap,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=15)
        rows = []
        for r in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
            rows.append(dict(index=int(r[0]), name=r[1], uuid=r[2], compute_capability=r[3],
                             driver=r[4], total_mib=float(r[5]), free_mib=float(r[6])))
        if any(not all(math.isfinite(g[k]) for k in ("total_mib", "free_mib")) or
               g["total_mib"] <= 0 or not 0 <= g["free_mib"] <= g["total_mib"] for g in rows):
            raise ValueError("invalid GPU memory telemetry")
        error = None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        rows, error = [], str(e)
    packages = {}
    for p in ("vllm", "torch"):
        try:
            packages[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            packages[p] = None
    cuda = None
    if packages["torch"]:
        try:
            probe = subprocess.run([sys.executable, "-c",
                "import torch,json;print(json.dumps({'build_cuda':torch.version.cuda,'available':torch.cuda.is_available(),'device_count':torch.cuda.device_count()}))"],
                capture_output=True, text=True, timeout=20, check=True)
            cuda = json.loads(probe.stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            cuda = {"available": False, "probe_failed": True}
    return {"gpus": rows, "packages": packages, "detection_error": error,
            "cuda_runtime": cuda, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "host_memory": host_memory(),
            "note": "compute capability does not establish native MX kernel availability; probe the installed backend on actual tensors"}


def kv_dtype_accounting(profile, config, capabilities=None):
    """Effective K/V element size for the configured dtype, with provenance.

    ``auto`` resolves to the profile's declared engine default (the Qwen4
    recipe: ``nvfp4``); an explicit server value wins.  A declared NVFP4
    default is auto-mounted only on the SM100 family, so on other detected
    hardware the accounting falls back to FP8 exactly like the argv does
    (``optimization.effective_kv_dtype``); an explicit server value is never
    silently replaced here.  NVFP4 has no integer element size, so it is
    reported as the recipe's ~1/3.6-of-BF16 ratio.
    """
    configured = getattr(config, "kv_cache_dtype", "auto")
    if not isinstance(configured, str) or not configured:
        configured = "auto"
    engine = getattr(profile, "engine", None) if profile is not None else None
    declared = engine.kv_cache_dtype if engine is not None else None
    if configured == "auto":
        if declared:
            dtype, source = declared, "engine_recipe_default"
        else:
            dtype = "float32" if getattr(config, "activation_dtype", "bfloat16") == "float32" else "bfloat16"
            source = "activation_dtype_default"
    else:
        dtype, source = configured, "server_config"
    if (dtype == "nvfp4" and source == "engine_recipe_default"
            and capabilities and not sm100_family(capabilities)):
        # The argv falls back to FP8 off the SM100 family; the capacity
        # estimate must follow it, or sm120 cards report ~1.8x the KV room
        # they will actually get.
        dtype = "fp8"
        source = "engine_recipe_default_sm100_only"
        accounting = {"kv_cache_dtype": dtype, "source": source,
                      "declared_kv_cache_dtype": "nvfp4",
                      "fallback_reason": "nvfp4_kv_requires_sm100_family",
                      "element_bytes": _KV_BYTES_PER_ELEMENT.get(dtype),
                      "compression_from_bf16": None,
                      "recipe": engine.source if engine is not None else None,
                      "verification": "pending_verification"}
        return accounting
    accounting = {"kv_cache_dtype": dtype, "source": source,
                  "element_bytes": _KV_BYTES_PER_ELEMENT.get(dtype),
                  "compression_from_bf16": None,
                  "recipe": engine.source if engine is not None else None}
    if dtype == "nvfp4":
        accounting.update(element_bytes=2 / NVFP4_KV_BF16_RATIO,
                          compression_from_bf16=NVFP4_KV_BF16_RATIO)
    return accounting


def profile_kv_geometry(profile, config, capabilities=None):
    """Declared KV geometry for the configured dtype, with dtype provenance."""
    accounting = kv_dtype_accounting(profile, config, capabilities)
    if accounting["element_bytes"] is None:
        raise ValueError(f"unsupported kv cache dtype for declared KV geometry: {accounting['kv_cache_dtype']}")
    if accounting["compression_from_bf16"] is not None:
        # kv_geometry() takes whole element bytes; scale the declared BF16
        # geometry by the recipe ratio instead of inventing a 0.5-byte layout.
        geometry = dict(profile.kv_geometry(2))
        geometry.update(
            element_bytes=accounting["element_bytes"],
            kv_bytes_per_token_per_sequence=round(
                geometry["kv_bytes_per_token_per_sequence"] / accounting["compression_from_bf16"]),
            declared_bf16_element_bytes=2,
            compression_from_bf16=accounting["compression_from_bf16"],
            note=("declared BF16 KV geometry scaled by the recipe's ~1/3.6 NVFP4 claim; "
                  "layout, padding and scales are not measured"),
        )
    else:
        geometry = profile.kv_geometry(accounting["element_bytes"])
    geometry["kv_cache_dtype"] = accounting["kv_cache_dtype"]
    geometry["dtype_source"] = accounting["source"]
    if accounting.get("declared_kv_cache_dtype"):
        geometry["declared_kv_cache_dtype"] = accounting["declared_kv_cache_dtype"]
    if accounting.get("fallback_reason"):
        geometry["dtype_fallback_reason"] = accounting["fallback_reason"]
    if accounting.get("verification"):
        geometry["verification"] = accounting["verification"]
    if accounting["recipe"]:
        geometry["dtype_recipe"] = accounting["recipe"]
    return geometry


def _profile_summary(profile):
    return {"name": profile.name, "repo_id": profile.repo_id,
            "model_type": profile.model_type, "text_model_type": profile.text_model_type,
            "hybrid": profile.hybrid,
            "full_attention_layers": profile.full_attention_layers,
            "linear_attention_layers": profile.linear_attention_layers,
            "native_context": profile.native_context,
            "moe": profile.moe, "num_experts": profile.num_experts,
            "experts_per_token": profile.experts_per_token,
            "mtp_layers": profile.mtp_layers, "vision": profile.vision,
            "vision_layers": profile.vision_layers,
            "declaration": profile.declaration, "facts_source": profile.facts_source}


def recommend(report, hardware, config):
    t = report["text_config"]
    positive = lambda n: type(n) is int and n > 0
    profile = model_profile.resolve(report)
    warnings = []
    weight_baseline = report["weight_bytes"]
    if profile is None:
        # Only ordinary full attention can use this estimate. Hybrid/state-space needs its own accounting.
        supported = not any(k in t for k in ("layer_types", "linear_num_key_heads", "ssm_cfg"))
        layers, heads, dim = t.get("num_hidden_layers"), t.get("num_key_value_heads"), t.get("head_dim")
        hidden, attention_heads = t.get("hidden_size"), t.get("num_attention_heads")
        if dim is None and positive(hidden) and positive(attention_heads) and hidden % attention_heads == 0:
            dim = hidden // attention_heads
        kv_element_bytes = (4 if config.activation_dtype == "float32" else 2) if config.kv_cache_dtype in {"auto", "bfloat16"} else 1
        kv_per_token = 2 * layers * heads * dim * kv_element_bytes if supported and all(positive(n) for n in (layers, heads, dim)) else None
        result = {"weight_bytes_on_disk": report["weight_bytes"], "kv_bytes_per_token_per_sequence": kv_per_token,
                  "status": "estimate_only", "gpu_recommendations": [],
                  "assumptions": "single GPU; full-attention unsharded KV only; on-disk weights are a lower bound; 20% free memory reserved for runtime; no invented MX savings"}
    else:
        capabilities = [str(g.get("compute_capability")) for g in hardware.get("gpus", [])]
        accounting = kv_dtype_accounting(profile, config, capabilities)
        try:
            geometry = profile_kv_geometry(profile, config, capabilities)
            kv_per_token = geometry["kv_bytes_per_token_per_sequence"]
        except (ValueError, TypeError):
            geometry, kv_per_token = None, None
            warnings.append("kv_geometry_unavailable")
        linear_state = linear_state_accounting(profile, config)
        if linear_state is not None:
            # The recurrent state is not free: it lives in the same KV cache
            # pool as the attention blocks (MambaSpec), so the context estimate
            # must deduct it once per concurrency slot.
            warnings.append("linear_state_occupies_kv_cache_pool")
        engine = profile.engine
        if engine is not None and engine.gpu_weight_bytes:
            weight_baseline = engine.gpu_weight_bytes
            weights_baseline_source = "recipe_fp8_default"
            if report["weight_bytes"] > weight_baseline:
                warnings.append("checkpoint_weights_exceed_recipe_fp8_baseline")
        else:
            weights_baseline_source = "on_disk_checkpoint_lower_bound"
            warnings.append("recipe_weight_baseline_not_declared")
        # Host table sizing follows the checkpoint's declared storage dtype,
        # not the recipe's FP8 example number.
        host_requirement = host_ngram_requirement(profile, hardware)
        if host_requirement is not None and host_requirement.get("below_requirement"):
            warnings.append("host_ram_below_ngram_table_requirement")
        host_memory_requirement = {
            "host_ngram_bytes": (host_requirement or {}).get("host_ngram_bytes"),
            "elements": (host_requirement or {}).get("elements"),
            "embedding_dtype": (host_requirement or {}).get("embedding_dtype"),
            "element_bytes": (host_requirement or {}).get("element_bytes"),
            "table_source": (host_requirement or {}).get("source"),
            "required_bytes": (host_requirement or {}).get("required_bytes"),
            "detected_host_memory": hardware.get("host_memory"),
            "linear_state_bytes_per_sequence": (linear_state or {}).get("bytes_per_sequence"),
            "scope": ("host-resident n-gram/PLE lookup table estimated from the checkpoint's "
                      "declared element count and storage dtype (Qwen4: 20.48B elements -> BF16 "
                      "40.96 GB, FP8 20.48 GB, NVFP4 11.52 GB), plus per-sequence GDN state; "
                      "host RAM must also cover runtime margin")}
        result = {"weight_bytes_on_disk": report["weight_bytes"],
                  "weights_baseline_bytes": weight_baseline,
                  "weights_baseline_source": weights_baseline_source,
                  "kv_bytes_per_token_per_sequence": kv_per_token,
                  "status": "estimate_only", "gpu_recommendations": [],
                  "model_profile": _profile_summary(profile),
                  "kv_geometry": geometry,
                  "linear_state": linear_state,
                  "host_memory_requirement": host_memory_requirement,
                  "warnings": warnings,
                  "assumptions": ("single GPU; profile estimates use declared architecture facts and upstream "
                                  "serving-recipe defaults; weights baseline is the recipe FP8 default and NOT the "
                                  "on-disk checkpoint size; KV counts only declared full-attention layers; the "
                                  "GDN/PLE recurrent state is deducted once per concurrency slot from the same KV "
                                  "pool; NVFP4 KV is the recipe's ~1/3.6-of-BF16 arithmetic, not a measurement; "
                                  "20% free memory reserved for runtime")}
        linear_state_bytes = (linear_state or {}).get("bytes_per_sequence") or 0
        linear_state_total = linear_state_bytes * config.max_num_seqs
        if geometry is not None:
            geometry["linear_state_bytes_per_sequence"] = linear_state_bytes
            geometry["linear_state_total_bytes"] = linear_state_total
        result["kv_budget"] = {
            "requested_concurrency": config.max_num_seqs,
            "linear_state_bytes_per_sequence": linear_state_bytes,
            "linear_state_total_bytes": linear_state_total,
            "note": ("linear-attention recurrent state shares the KV cache pool and is "
                     "deducted once per concurrency slot")}
        if accounting["kv_cache_dtype"] == "nvfp4" or accounting.get("declared_kv_cache_dtype") == "nvfp4":
            # Unified QSA gate: engine support (head_dim==256 and major 8/9/10)
            # and Oryn's stricter SM100-only default are reported separately,
            # including when the capacity estimate fell back to FP8 off SM100.
            nvfp4_policy, nvfp4_warnings = _nvfp4_kv_policy(profile, hardware)
            result["nvfp4_kv_policy"] = nvfp4_policy
            if geometry is not None:
                geometry["nvfp4_kv_policy"] = nvfp4_policy
            for token in nvfp4_warnings:
                if token not in warnings:
                    warnings.append(token)
    for gpu in hardware["gpus"]:
        budget = min(gpu["free_mib"] * 2**20, gpu["total_mib"] * 2**20 * gpu_target(config)) * 0.8
        weight_remaining = budget - weight_baseline
        linear_total = ((linear_state or {}).get("bytes_per_sequence", 0) * config.max_num_seqs
                        if profile is not None else 0)
        kv_remaining = weight_remaining - linear_total
        cap = max(0, min(config.max_model_len, int(kv_remaining / (kv_per_token * config.max_num_seqs)))) if kv_per_token else None
        row = {"gpu": gpu["name"], "estimated_context_at_requested_concurrency": cap,
            "requested_concurrency": config.max_num_seqs, "weights_fit_lower_bound": weight_remaining > 0,
            "precision": "preserve checkpoint format until kernels and quality are verified"}
        if profile is not None:
            row.update(weights_baseline_bytes=weight_baseline,
                       weights_baseline_source=weights_baseline_source,
                       weights_baseline_fits=weight_remaining > 0,
                       linear_state_bytes_total=linear_total,
                       kv_budget_bytes_after_weights_and_state=kv_remaining)
            if linear_total:
                row["linear_state_fits_kv_budget"] = kv_remaining > 0
            if weight_remaining <= 0 and "gpu_weights_exceed_budget" not in warnings:
                warnings.append("gpu_weights_exceed_budget")
            elif kv_remaining <= 0 and "linear_state_exceeds_remaining_kv_budget" not in warnings:
                warnings.append("linear_state_exceeds_remaining_kv_budget")
        if architecture(gpu).startswith("blackwell"):
            row.update(precision="prefer NVFP4; fallback to standard FP4/MXFP4 with a separately exported checkpoint",
                       weight_format_preference=["NVFP4", "FP4"],
                       nvfp4_validation="not_tested_excluded",
                       preference_note="user-selected recommendation, not a measured advantage; estimates use the current checkpoint only",
                       fallback_policy="select a compatible standard FP4/MXFP4 checkpoint explicitly; no automatic conversion or model substitution")
        result["gpu_recommendations"].append(row)
    return result

"""Opt-in scheduler policies; vLLM retains authority over actual kernel dispatch."""
import hashlib
import json
import re
from pathlib import Path
from .rtx_policy import defaults as rtx_defaults, eligible
from . import model_profile as model_profiles


def declared_profile(config, report=None):
    """Prefer checkpoint geometry and PLE format over the repository template."""
    from dataclasses import replace
    from .model import json_object
    repository = getattr(config, 'repository', None)
    path = getattr(repository, 'path', '')
    profile = model_profiles.resolve(report)
    if profile is None and path:
        try:
            profile = model_profiles.resolve(json_object((Path(path) / 'config.json').read_text()))
        except (OSError, ValueError, TypeError, RecursionError):
            pass
    if profile is None:
        return model_profiles.for_repo_id(getattr(repository, 'repo_id', ''))
    if (_qwen4_target(profile) and profile.ple_layers and not profile.ple_embedding_dtype
            and _nvfp4_ple_declared(profile, _mixed_modelopt_recipe(path))):
        profile = replace(profile, ple_embedding_dtype='nvfp4')
    return profile


# Pinned Qwen4 QSA supports SM89 through SM12x; the SM11x/12x path was added
# by vLLM #72087. Selection remains subject to installed-engine preflight.
QSA_NVFP4_KV_CAPABILITY_MAJORS = (8, 9, 10, 11, 12)
QSA_NVFP4_KV_HEAD_DIM = 256
SM100_COMPUTE_CAPABILITY_MAJOR = "10"
_NVFP4_POLICY_NOTE = ("Qwen4 QSA supports NVFP4 KV on SM89 through SM12x; "
                      "the Blackwell default still requires a compatible installed engine")

# Qwen4 mounts MegaMoE only when moe_backend is one of the native MegaMoE
# backends (upstream vllm/config/kernel.py:NATIVE_MEGA_MOE_BACKENDS); the
# engine's own "auto" never selects it.  These are hardware-adaptive
# candidates, not measured winners, and an explicit config value always wins.
QWEN4_MEGA_MOE_BACKEND = "deep_gemm_mega_moe"
SM12X_FLASHINFER_BACKEND = "flashinfer_b12x"
SM12X_NATIVE_FP4_BACKEND = "b12x"
SM100_NATIVE_FP4_BACKEND = "cutlass"
SM12X_COMPUTE_CAPABILITY_MAJOR = 12
_NVFP4_WEIGHT_QUANTIZATIONS = frozenset({"nvfp4", "nvfp4_per_token", "nvfp4_weight_only"})
_MXFP4_WEIGHT_QUANTIZATIONS = frozenset({"mxfp4", "mxfp4_hadamard32", "fp4"})

# Explicit backend values whose kernel family rejects some devices outright.
# These are startup failures, not slow paths: MegaMoE raises unless the GPU is
# SM90 or SM100 family (vllm/model_executor/layers/fused_moe/
# deep_gemm_mega_moe.py:216-234); the SM12x FP4 kernels are sm120-specific.
MOE_BACKEND_CAPABILITY_MAJORS = {
    QWEN4_MEGA_MOE_BACKEND: (9, 10),
    SM12X_NATIVE_FP4_BACKEND: (12,),
    SM12X_FLASHINFER_BACKEND: (12,),
}


def moe_backend_support(backend, capabilities):
    """False when ``backend`` is known to reject these devices, else None.

    ``None`` means the backend has no declared hardware gate here (for example
    the engine's own ``auto`` or ``triton``); that is not a support claim.
    """
    required = MOE_BACKEND_CAPABILITY_MAJORS.get(backend)
    if required is None:
        return None
    majors = [_capability_major(capability) for capability in capabilities]
    if not majors or any(major is None for major in majors):
        return None
    return all(major in required for major in majors)


def _qwen4_target(profile):
    return bool(profile is not None and (model_profiles.is_qwen4(profile.model_type) or
                                        model_profiles.is_qwen4(profile.text_model_type)))


def qwen4_automatic_preset(config, profile):
    """Apply target hardware defaults independently of constitution identity.

    Oryn explicitly opts into its preset. A custom Qwen4 uses the same hardware
    defaults only until the operator chooses a quantization or backend override.
    """
    if not _qwen4_target(profile):
        return False
    if getattr(config, 'model_identity', None) == 'oryn':
        return True
    return (getattr(config, 'kv_cache_dtype', 'auto') == 'auto'
            and getattr(config, 'moe_backend', 'auto') == 'auto'
            and getattr(config, 'quantization_override', None) is None)


def _mixed_modelopt_recipe(path):
    if not path:
        return None
    try:
        from .model import json_object
        root = Path(path)
        config = json_object((root / 'config.json').read_text())
        quant = config.get('quantization_config')
        if not isinstance(quant, dict):
            text = config.get('text_config')
            quant = text.get('quantization_config') if isinstance(text, dict) else None
        method = quant.get('quant_method') if isinstance(quant, dict) else None
        recipe = quant.get('quantization', quant) if isinstance(quant, dict) else None
        if not isinstance(recipe, dict) or not isinstance(recipe.get('quantized_layers'), dict):
            if quant is not None and not (
                    isinstance(method, str) and method.lower().startswith('modelopt')
                    and isinstance(recipe, dict) and (method.lower() == 'modelopt_mixed'
                    or str(recipe.get('quant_algo', '')).upper() == 'MIXED_PRECISION')):
                return None
            sidecar = json_object((root / 'hf_quant_config.json').read_text())
            if (not isinstance(sidecar.get('producer'), dict)
                    or sidecar['producer'].get('name') != 'modelopt'):
                return None
            recipe = sidecar.get('quantization', sidecar)
            method = 'modelopt'
        if not isinstance(method, str) or not method.lower().startswith('modelopt'):
            return None
        if not isinstance(recipe, dict) or str(recipe.get('quant_algo', '')).upper() != 'MIXED_PRECISION':
            return None
        layers = recipe.get('quantized_layers')
        return recipe if isinstance(layers, dict) else None
    except (OSError, ValueError, TypeError, RecursionError):
        return None


def _nvfp4_ple_declared(profile, recipe):
    """Mirror the pinned PLE loader's dtype precedence and mixed lookup."""
    from fnmatch import fnmatchcase

    ids = getattr(profile, 'ple_layers', ())
    if not ids:
        return True
    dtype = getattr(profile, 'ple_embedding_dtype', None)
    if dtype is not None:
        return dtype == 'nvfp4'
    if not recipe:
        return False
    excluded = recipe.get('exclude_modules', recipe.get('ignore', []))
    if not isinstance(excluded, list) or not all(isinstance(x, str) for x in excluded):
        return False
    layers = recipe['quantized_layers']
    for index in ids:
        prefix = f'model.layers.{index}.ple.ngram_embedding'
        if any(pattern in prefix or fnmatchcase(prefix, pattern) for pattern in excluded):
            return False
        if prefix in layers:
            entries = [layers[prefix]]
        else:
            entries = [v for k, v in layers.items() if k.startswith(prefix + '.')]
        if not entries or any(not isinstance(v, dict) or
                              str(v.get('quant_algo', '')).upper() != 'NVFP4' for v in entries):
            return False
    return True


def _mixed_modelopt_expert_format(path, profile):
    """Recognize NVFP4 only when the mixed recipe covers every MoE layer.

    Qwen4's ModelOpt loader resolves routed expert algorithms from each
    layer's expert prefix (including unfused gate/up/down descendants).
    Mixed recipes omit unquantized modules, so one NVFP4 entry alone is not
    evidence that the whole backbone uses NVFP4.
    """
    recipe = _mixed_modelopt_recipe(path)
    if not recipe:
        return None
    try:
        layers = recipe['quantized_layers']
        count = getattr(profile, 'num_hidden_layers', None)
        if not isinstance(layers, dict) or type(count) is not int or count <= 0:
            return None
        found = {}
        for name, item in layers.items():
            match = re.search(r'(?:^|\.)layers\.(\d+)\.mlp\.(.+)$', str(name))
            if not match:
                continue
            index = int(match.group(1))
            suffix = match.group(2).removesuffix('.weight')
            if suffix == 'experts':
                projection = 'all'
            elif suffix in ('experts.w13_weight', 'experts.w2_weight'):
                projection = suffix
            elif suffix in ('gate_proj', 'up_proj', 'down_proj'):
                projection = suffix
            elif re.fullmatch(r'experts\.\d+\.(?:gate_proj|up_proj|down_proj)', suffix):
                projection = suffix
            else:
                continue
            algo = item.get('quant_algo') if isinstance(item, dict) else None
            value = algo.upper() if isinstance(algo, str) else None
            entries = found.setdefault(index, {})
            if projection in entries and entries[projection] != value:
                entries[projection] = None
            else:
                entries[projection] = value

        def covers_experts(entries):
            if not entries or any(algo != 'NVFP4' for algo in entries.values()):
                return False
            names = set(entries)
            if ('all' in names or {'experts.w13_weight', 'experts.w2_weight'} <= names
                    or {'gate_proj', 'up_proj', 'down_proj'} <= names):
                return True
            experts = getattr(profile, 'num_experts', None)
            if type(experts) is not int or experts <= 0:
                return False
            return all(f'experts.{expert}.{projection}' in names for expert in range(experts)
                       for projection in ('gate_proj', 'up_proj', 'down_proj'))

        if set(found) == set(range(count)) and all(covers_experts(entries) for entries in found.values()):
            return 'NVFP4'
    except (OSError, ValueError, TypeError, RecursionError):
        pass
    return None


def moe_quantization(config, profile):
    """Declared MoE weight quantization token, used to pick the SM12x backend.

    An explicit ``quantization_override['moe']`` wins; otherwise the
    checkpoint's declared ``quant_method`` is used.  Unknown stays unknown so
    the engine's own selection is never guessed at.
    """
    override = getattr(config, "quantization_override", None)
    if isinstance(override, dict):
        value = override.get("moe")
        if isinstance(value, str) and value:
            return value
    path = getattr(getattr(config, 'repository', None), 'path', '')
    if path:
        from .model import native_loading
        try:
            declared = native_loading(path)
        except (OSError, ValueError, TypeError):
            declared = None
        if declared and declared.get('supported') and declared.get('format') in ('NVFP4', 'MXFP4'):
            return declared['format'].lower()
        mixed = (_mixed_modelopt_expert_format(path, profile)
                 if qwen4_automatic_preset(config, profile) else None)
        if mixed:
            return mixed.lower()
    value = getattr(profile, "quantization", None) if profile is not None else None
    return value if isinstance(value, str) and value else None


def oryn_quantization_preset(config, profile, devices):
    """Check the declared Oryn checkpoint against the selected GPU family.

    This is metadata validation only. It does not prove the weight loader,
    packing, operand precision, or kernel actually executed on a GPU.
    The default Qwen4 target uses the hardware preset independent of identity;
    explicit custom-model precision or backend choices retain manual policy.
    """
    if not qwen4_automatic_preset(config, profile) or not devices:
        return None
    capabilities = [str(gpu.get('compute_capability', '')) for gpu in devices]
    if all(capability == '8.9' for capability in capabilities):
        expected = 'INT4'
    elif all(_capability_major(capability) in (10, 12) for capability in capabilities):
        if len({_capability_major(capability) for capability in capabilities}) > 1:
            return {'expected': 'NVFP4', 'supported': False, 'declared_format': None,
                    'reason': 'Qwen4 NVFP4 preset requires one Blackwell GPU family; '
                              'mixed SM100 and SM12x dispatch is not verified',
                    'verification': 'pending_verification'}
        expected = 'NVFP4'
    elif any(_capability_major(capability) is None for capability in capabilities):
        return None
    else:
        return {'expected': None, 'supported': False, 'declared_format': None,
                'reason': 'Qwen4 preset requires an all-Ada or all-Blackwell GPU selection',
                'verification': 'pending_verification'}
    path = getattr(getattr(config, 'repository', None), 'path', '')
    from .model import native_loading
    try:
        metadata = native_loading(path) if path else None
    except (OSError, ValueError, TypeError, RecursionError):
        metadata = None
    fmt = metadata.get('format') if isinstance(metadata, dict) else None
    supported = bool(isinstance(metadata, dict) and metadata.get('supported'))
    activation = metadata.get('activation_bits') if isinstance(metadata, dict) else None
    if expected == 'NVFP4':
        usable = fmt == 'NVFP4' and supported and activation == 4
    else:
        usable = fmt in ('INT4', 'W4A4') and supported and activation == 4
    reason = ('declared checkpoint matches preset; GPU execution still requires verification' if usable else
              f'Qwen4 {expected} preset requires a supported {expected} checkpoint and matching 4-bit '
              f'activation recipe; declared format {fmt or "unrecognized"}')
    if usable and expected == 'NVFP4' and not _nvfp4_ple_declared(
            profile, _mixed_modelopt_recipe(path) if metadata.get('loader') == 'modelopt_mixed' else None):
        usable = False
        reason = ('Qwen4 NVFP4 preset requires NVFP4 PLE for every PLE layer; '
                  'check ple_embedding_dtype and mixed ModelOpt layer exclusions')
    return {'expected': expected, 'supported': usable, 'declared_format': fmt,
            'activation_bits': activation, 'reason': reason, 'verification': 'pending_verification'}


def adaptive_moe_backend(config, profile, devices):
    """Choice for ``--moe-backend`` with its provenance.

    An explicit ``config.moe_backend`` always wins and is never overwritten.
    The declared Qwen4 target gets MegaMoE on the SM100 family; SM12x gets the
    FP4 backend matching declared 4-bit weights; every other combination keeps
    the upstream ``auto`` selection.  No choice here is a measured winner.
    """
    declared = getattr(config, "moe_backend", "auto")
    if declared != "auto":
        capabilities = [gpu.get("compute_capability") for gpu in (devices or [])]
        support = moe_backend_support(declared, capabilities)
        choice = {"selected": declared, "source": "config", "reason": "explicit_config",
                  "backend_supported": support}
        if support is False:
            # An explicit value is still the user's choice, but a backend that
            # raises at startup must never reach it: resolve() turns this into
            # a preflight problem.
            choice.update(reason="explicit_backend_hardware_unsupported",
                          hardware_unsupported=True,
                          required_capability_majors=list(MOE_BACKEND_CAPABILITY_MAJORS[declared]),
                          detected_compute_capabilities=[str(c) for c in capabilities if c is not None])
        return choice
    if not _qwen4_target(profile):
        return {"selected": "auto", "source": "default", "reason": "not_qwen4_target"}
    majors = [_capability_major(gpu.get("compute_capability")) for gpu in (devices or [])]
    if not majors or any(major is None for major in majors):
        return {"selected": "auto", "source": "default", "reason": "hardware_not_detected"}
    if all(major == int(SM100_COMPUTE_CAPABILITY_MAJOR) for major in majors):
        quantization = moe_quantization(config, profile)
        if quantization == 'nvfp4' and qwen4_automatic_preset(config, profile):
            # Fixed upstream CutlassExpertsFp4 accepts NVFP4×NVFP4 only on
            # SM100/SM12x. Explicit selection fails if unavailable rather than
            # falling through to Marlin or emulation in the NVFP4 oracle.
            return {"selected": SM100_NATIVE_FP4_BACKEND, "source": "hardware_adaptive",
                    "architecture": "blackwell_sm100", "reason": "sm100_nvfp4_weights",
                    "quantization": quantization, "verification": "pending_verification"}
        if quantization in _NVFP4_WEIGHT_QUANTIZATIONS:
            # The NVFP4 oracle has its own native backend selection. DeepGEMM
            # MegaMoE is not an NVFP4 oracle backend and would reject it.
            return {"selected": "auto", "source": "hardware_adaptive",
                    "architecture": "blackwell_sm100", "reason": "sm100_nvfp4_native_auto",
                    "quantization": quantization, "verification": "pending_verification"}
        return {"selected": QWEN4_MEGA_MOE_BACKEND, "source": "hardware_adaptive",
                "architecture": "blackwell_sm100", "reason": "qwen4_target_sm100_family",
                "quantization": moe_quantization(config, profile),
                "verification": "pending_verification"}
    if all(major == SM12X_COMPUTE_CAPABILITY_MAJOR for major in majors):
        quantization = moe_quantization(config, profile)
        if quantization == 'nvfp4_per_token':
            # This *online* shorthand is not the same thing as an NVFP4
            # checkpoint. Its upstream method requires the SM100 family, and
            # its per-token activation scheme is not supported by b12x.
            return {"selected": "auto", "source": "default",
                    "reason": "nvfp4_per_token_requires_sm100", "quantization": quantization}
        if quantization in _NVFP4_WEIGHT_QUANTIZATIONS:
            # Both SM12x FP4 backends accept NVFP4 (flashinfer_b12x only NVFP4;
            # b12x also NVFP4/MXFP4 W4A16/W4A8).  Prefer b12x: upstream keeps
            # flashinfer_b12x out of auto-selection until its SM121 MMA guard is
            # resolved (docs/qwen4-quantization.md §6), so it is the alternate.
            return {"selected": SM12X_NATIVE_FP4_BACKEND, "source": "hardware_adaptive",
                    "architecture": "blackwell_sm12x", "reason": "sm12x_nvfp4_weights",
                    "quantization": quantization, "alternates": [SM12X_FLASHINFER_BACKEND],
                    "verification": "pending_verification"}
        if quantization in _MXFP4_WEIGHT_QUANTIZATIONS:
            # MXFP4 W4A16/W4A8 exists only on the b12x kernel family.
            return {"selected": SM12X_NATIVE_FP4_BACKEND, "source": "hardware_adaptive",
                    "architecture": "blackwell_sm12x", "reason": "sm12x_mxfp4_weights",
                    "quantization": quantization, "alternates": [],
                    "verification": "pending_verification"}
        return {"selected": "auto", "source": "default",
                "reason": "sm12x_quantization_not_declared", "quantization": quantization}
    return {"selected": "auto", "source": "default", "reason": "architecture_requires_auto"}


def _capability_major(capability):
    major = str(capability).split(".", 1)[0]
    return int(major) if major.isdigit() else None


def nvfp4_kv_supported(capabilities, head_dim):
    """Whether the Qwen4 QSA NVFP4 KV path accepts every detected device.

    Mirrors pinned QSA: ``head_dim == 256`` and capability 8.9 through 12.x.
    An empty or
    undecodable capability list is *not* support: unknown hardware is never
    optimistically accepted.  This is the shared implementation used by both
    ``hardware`` and ``optimization`` so the two gates cannot drift.
    """
    if type(head_dim) is not int or head_dim != QSA_NVFP4_KV_HEAD_DIM:
        return False
    def supported(capability):
        parts = str(capability).split('.')
        return (len(parts) == 2 and all(part.isdigit() for part in parts)
                and (8, 9) <= (int(parts[0]), int(parts[1])) < (13, 0))
    return bool(capabilities) and all(supported(capability) for capability in capabilities)


def nvfp4_kv_capable(capabilities):
    """Capability-only view of the QSA gate for a 256-head-dim target."""
    return nvfp4_kv_supported(capabilities, QSA_NVFP4_KV_HEAD_DIM)


def sm100_family(capabilities):
    """Whether every detected capability belongs to the SM100 family.

    Oryn's product policy auto-mounts the declared NVFP4 KV default only here;
    the engine-side gate is :func:`nvfp4_kv_supported` and is broader.
    """
    majors = [_capability_major(capability) for capability in capabilities]
    return bool(majors) and all(major == int(SM100_COMPUTE_CAPABILITY_MAJOR) for major in majors)


def _sm100_family(capabilities):
    return sm100_family(capabilities)


def effective_kv_dtype(config, profile, devices):
    """KV cache dtype the argv should mount, with its hardware policy.

    An explicit ``config.kv_cache_dtype`` wins over the target profile's
    declared default.  The pinned QSA capability gate and Oryn's Blackwell
    default are reported separately. A blocked preset has no selected dtype.
    Outside the target presets an explicit request is never
    silently replaced, only preserved and flagged.  ``bfloat16`` keeps its
    argv mapping to ``auto`` with ``--dtype bfloat16`` while the declared value
    stays visible.
    """
    requested = config.kv_cache_dtype
    source = "config"
    if requested == "auto" and profile is not None and profile.engine is not None and profile.engine.kv_cache_dtype:
        requested = profile.engine.kv_cache_dtype
        source = "model_profile"
    selected = "auto" if requested == "bfloat16" else requested
    capabilities = {str(gpu.get("compute_capability")) for gpu in (devices or [])}
    policy = {"requested": requested, "source": source, "selected": selected,
              "detected_compute_capabilities": sorted(capabilities),
              "engine_nvfp4_gate": {"capability_majors": list(QSA_NVFP4_KV_CAPABILITY_MAJORS),
                                    "head_dim": QSA_NVFP4_KV_HEAD_DIM}}
    automatic = config.kv_cache_dtype == "auto" and qwen4_automatic_preset(config, profile)
    if automatic and capabilities == {"8.9"}:
        policy.update(requested="int4", source="hardware_preset", selected=None,
                      engine_supported=False, verification="unsupported",
                      reason="Ada INT4 preset requires Qwen4 QSA INT4 KV support")
        return None, policy
    if selected != "nvfp4":
        return selected, policy
    head_dim = getattr(profile, "head_dim", None) if profile is not None else None
    policy["head_dim"] = head_dim
    if not capabilities:
        policy.update(engine_supported=None, hardware="not_detected",
                      verification="pending_verification")
        return selected, policy
    engine_supported = nvfp4_kv_supported(capabilities, head_dim)
    policy["engine_supported"] = engine_supported
    if not engine_supported:
        majors = sorted(major for major in (_capability_major(c) for c in capabilities)
                        if major is not None)
        reason = ("qsa_nvfp4_kv_unsupported_on_sm120" if 12 in majors
                  else "qsa_nvfp4_kv_unsupported_on_detected_hardware")
        policy.update(verification="pending_verification", note=_NVFP4_POLICY_NOTE,
                      oryn_default_selected=False)
        if automatic and all(_capability_major(c) in (10, 12) for c in capabilities):
            policy.update(selected=None, reason="Blackwell NVFP4 preset requires QSA head_dim=256")
            return None, policy
        if source == "model_profile":
            policy.update(selected="fp8", reason=reason)
            return "fp8", policy
        # Never silently replace an explicit user request; keep it and flag it.
        policy.update(warning="nvfp4_kv_outside_sm100_family_explicit_request",
                      engine_unsupported_reason=reason)
        return selected, policy
    blackwell = all(_capability_major(capability) in (10, 12) for capability in capabilities)
    policy.update(default_selected=blackwell, oryn_default_selected=blackwell,
                  qat_required=True, verification="pending_verification")
    if not blackwell:
        reason = "nvfp4_kv_engine_supported_not_oryn_default_outside_sm100"
        policy.update(reason=reason, note=_NVFP4_POLICY_NOTE)
        if source == "model_profile":
            policy.update(selected="fp8")
            return "fp8", policy
        policy.update(warning="nvfp4_kv_outside_sm100_family_explicit_request")
        return selected, policy
    return selected, policy


def _kv_signature(config, profile, devices):
    """Declared KV format for the execution signature; never a measured saving."""
    dtype, policy = effective_kv_dtype(config, profile, devices)
    entry = {'declared': policy['requested'], 'selected': policy['selected'],
             'source': policy['source']}
    if policy.get('reason') or policy.get('warning'):
        entry.update({'reason': policy.get('reason') or policy.get('warning'),
                      'detected_compute_capabilities': policy['detected_compute_capabilities'],
                      'verification': policy['verification']})
    elif policy['requested'] == 'nvfp4':
        entry['verification'] = policy['verification']
        if policy.get('hardware'):
            entry['hardware'] = policy['hardware']
    try:
        if dtype in {'auto', 'bfloat16', 'fp8', 'fp8_e4m3', 'fp8_e5m2'}:
            element_bytes = 2 if dtype in {'auto', 'bfloat16'} else 1
            geometry = profile.kv_geometry(element_bytes)
            entry.update({'element_bytes': element_bytes,
                          'bytes_per_token_per_sequence': geometry['kv_bytes_per_token_per_sequence'],
                          'scope': geometry['scope']})
        elif dtype == 'nvfp4':
            # NVFP4 is engine-packed (recipe reports about 1/3.6 of BF16), not
            # an exact two-byte layout; do not fabricate a per-token byte count.
            entry.update({'element_bytes': None,
                          'note': 'engine-packed NVFP4 KV; upstream recipe reports about 1/3.6 of BF16, '
                                  'not an exact per-token byte count'})
    except ValueError as e:
        entry['unavailable'] = str(e)
    return entry


def _declared_signature(config, profile, devices):
    if profile is None:
        return {}
    return {'model_type': profile.model_type or profile.text_model_type,
            'hybrid_attention': profile.hybrid,
            'kv_geometry': _kv_signature(config, profile, devices)}


def selected_devices(hardware):
    """Never target physical GPU 0 when CUDA_VISIBLE_DEVICES maps another GPU."""
    gpus = hardware.get("gpus", [])
    visible = hardware.get("cuda_visible_devices")
    if visible is None:
        return gpus
    if not visible or visible == "-1":
        return []
    picked = []
    for item in visible.split(","):
        token = item.strip()
        matches = [g for g in gpus if str(g["index"]) == token] if token.isdigit() else [g for g in gpus if g.get("uuid", "").startswith(token) and token.startswith("GPU-")]
        if len(matches) != 1 or matches[0] in picked:
            return []  # MIG/unknown remaps require a runtime-aware probe, never a guessed device.
        picked.append(matches[0])
    return picked


def architecture(gpu):
    capability = str(gpu.get("compute_capability", ""))
    if capability == "8.9":
        return "ada"
    if capability in {"10.0", "10.1", "10.3"}:
        return "blackwell_sm100"
    if capability in {"12.0", "12.1"}:
        return "blackwell_sm120"
    return "portable"


def resolve(config, hardware):
    visible = selected_devices(hardware)
    devices = visible[:config.tensor_parallel_size]
    families = {architecture(g) for g in devices}
    automatic = next(iter(families)) if len(families) == 1 and len(devices) == config.tensor_parallel_size else "portable"
    requested = config.performance_profile
    profile = automatic if requested == "auto" else requested
    declared = declared_profile(config)
    target = bool(declared is not None and (model_profiles.is_qwen4(declared.model_type) or
                                            model_profiles.is_qwen4(declared.text_model_type)))
    int4 = None
    if requested == 'auto' and profile == 'ada':
        from .int4 import checkpoint
        int4 = checkpoint(config.repository.path)
        if int4 is None:
            profile = 'portable'
    problems = []
    if requested not in {"auto", "portable"} and automatic != requested:
        problems.append("requested architecture profile does not match every selected GPU")
    preset = oryn_quantization_preset(config, declared, devices)
    if preset is not None:
        dtype, policy = effective_kv_dtype(config, declared, devices)
        if dtype is None:
            problems.append(policy['reason'])
    if preset is not None and not preset['supported']:
        problems.append(preset['reason'])
    if target and getattr(config, 'model_identity', None) == 'oryn':
        # The Oryn profile is the strict hardware preset. Online overrides
        # replace checkpoint methods and can re-quantize even BF16-sensitive
        # modules; custom models retain the operator's explicit choices.
        if getattr(config, 'quantization_override', None):
            problems.append('Oryn hardware preset does not accept online quantization overrides; '
                            'use the declared pre-quantized checkpoint')
        if preset and preset.get('expected') == 'NVFP4':
            if config.kv_cache_dtype not in ('auto', 'nvfp4'):
                problems.append('Oryn Blackwell preset requires NVFP4 KV; '
                                'the explicit KV dtype conflicts with the preset')
            # These pinned oracle backends either dequantize to 16-bit or
            # emulate NVFP4 instead of using the requested native FP4 path.
            if config.moe_backend in ('marlin', 'emulation'):
                problems.append('Oryn Blackwell preset requires a native NVFP4 MoE backend; '
                                f'{config.moe_backend} cannot guarantee native NVFP4 computation')
    options = {}
    if profile != "portable" and not problems:
        # Initial search points, not benchmark winners. Total capacity makes them stable across requests.
        total = min(g["total_mib"] for g in devices) if devices else 0
        budget = 2048 if profile == "ada" and total <= 20 * 1024 else 4096
        if total >= 64 * 1024 and profile.startswith("blackwell"):
            budget = 8192
        options = {"chunked_prefill": True, "max_num_batched_tokens": max(budget, config.max_num_seqs)}
        if config.rtx_architecture_optimization and eligible(devices):
            options.update(rtx_defaults(config, devices))
    for name in ("chunked_prefill", "max_num_batched_tokens", "enforce_eager", "cudagraph_capture_sizes"):
        if getattr(config, name) is not None:
            options[name] = getattr(config, name)
    if options.get("enforce_eager") is True:
        options.pop("cudagraph_capture_sizes", None)
    # Qwen4 binds its attention backend inside the model (QSA); an explicit
    # --attention-backend never applies and must not enter the argv.
    if config.attention_backend and not target:
        options["attention_backend"] = config.attention_backend
    moe_backend = adaptive_moe_backend(config, declared, devices)
    override = getattr(config, 'quantization_override', None)
    if (isinstance(override, dict) and override.get('moe') == 'nvfp4_per_token'
            and any(major is not None and major != 10
                    for major in (_capability_major(gpu.get('compute_capability')) for gpu in devices))):
        # vLLM's Nvfp4OnlineMoEMethod accepts CUDA SM100 only; assigning
        # b12x on SM12x would fail both this gate and its per-token oracle.
        problems.append('online nvfp4_per_token MoE requires the SM100 CUDA family; '
                        'the pinned vLLM does not support it on the selected devices')
    if (isinstance(override, dict) and override.get('moe') == 'nvfp4_per_token'
            and config.moe_backend not in ('auto', 'flashinfer_trtllm', 'flashinfer_cutedsl', 'emulation')):
        problems.append('moe backend %s does not support nvfp4_per_token activation in pinned vLLM'
                        % config.moe_backend)
    if moe_backend["selected"] != "auto":
        options["moe_backend"] = moe_backend["selected"]
    if moe_backend.get("hardware_unsupported"):
        # A backend that raises during engine startup must block the launch
        # instead of being mounted anyway; the explicit value is not rewritten.
        problems.append(
            "moe backend %s is unsupported on the detected compute capabilities %s; "
            "it requires capability majors %s and would fail at startup "
            "(pending_verification)" % (moe_backend["selected"],
                                        moe_backend["detected_compute_capabilities"],
                                        moe_backend["required_capability_majors"]))
    batch = options.get("max_num_batched_tokens")
    if batch is not None and batch < config.max_num_seqs:
        problems.append("token batch must cover at least one token per sequence")
    if batch is not None and options.get("chunked_prefill") is False and batch < config.max_model_len:
        problems.append("unchunked prefill requires token batch >= max_model_len")
    if config.activation_dtype == "bfloat16" and any(str(g["compute_capability"]).split(".")[0].isdigit() and int(str(g["compute_capability"]).split(".")[0]) < 8 for g in devices):
        problems.append("BF16 activation requires a compatible GPU; select half/auto with a compatible checkpoint")
    signature = {"profile": profile, "options": options, "activation_dtype": config.activation_dtype}
    if moe_backend["selected"] != "auto":
        signature["moe_backend_policy"] = moe_backend
    signature.update(_declared_signature(config, declared, devices))
    if preset is not None:
        signature['oryn_quantization_preset'] = preset
    if int4 is not None:
        signature['int4_checkpoint'] = int4
    if profile != "portable" and config.rtx_architecture_optimization and eligible(devices):
        signature["rtx_kernel_policy"] = "sm89_marlin_sm120_native_v1"
    result = {**signature, "signature": hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest(),
              "problems": problems, "selected_gpus": devices,
              "status": "unmeasured_candidate" if profile != "portable" else "upstream_defaults",
              "kernel_dispatch": (("rtx_gated_upstream_kernels" if "rtx_kernel_policy" in signature else "upstream_auto")
                                  if moe_backend["selected"] == "auto" else
                                  "explicit_override_requires_validation" if moe_backend["source"] == "config"
                                  else "hardware_adaptive_requires_validation"),
              "note": "No weight conversion, activation quantization or native MX capability is implied by scheduler settings"}
    if moe_backend["selected"] != "auto":
        # Only an actual selection enters the result: untouched non-target plans
        # keep their historical shape for the frozen baseline comparisons.
        result["moe_backend"] = moe_backend
    if target and config.attention_backend:
        result["attention_backend_ignored"] = {"requested": config.attention_backend,
                                               "reason": "qwen4_qsa_binds_attention_backend"}
    return result


def tuning_grid(config, hardware):
    plan = resolve(config, hardware)
    declared = declared_profile(config)
    base = {"performance_profile": "portable", "activation_dtype": config.activation_dtype,
            "chunked_prefill": None, "max_num_batched_tokens": None, "enforce_eager": None,
            "attention_backend": None, "moe_backend": "auto"}
    # Eager explicitly suppresses automatic AV. The candidate grid may remove
    # eager to compare graph configurations; do not silently turn MTP on.
    if config.mtp_enabled is None and config.enforce_eager is True and config.mtp_adaptive_verification:
        base['mtp_enabled'] = False
    if "rtx_kernel_policy" in plan:
        base["cudagraph_capture_sizes"] = None
    variants = [{"id": "upstream-baseline", "settings": base}]
    if plan["profile"] != "portable" and not plan["problems"]:
        variants += [{"id": f"{plan['profile']}-batch-{n}", "settings": {**base, "performance_profile": plan["profile"],
                     "chunked_prefill": True, "max_num_batched_tokens": n}} for n in (2048, 4096, 8192)]
        # Native adaptive verification needs CUDA graphs. Do not generate a
        # candidate that fails config validation or silently changes MTP mode.
        from .speculation import enabled
        if not (enabled(config) and config.mtp_adaptive_verification):
            variants.append({"id": "eager-control", "settings": {**base, "enforce_eager": True}})
    if declared is not None and declared.moe and not plan["problems"]:
        # Larger token batches are search points for the declared MoE target;
        # none of them is a measured winner.
        variants += [{"id": f"moe-search-batch-{n}", "search_point": True,
                      "settings": {**base, "chunked_prefill": True, "max_num_batched_tokens": n}}
                     for n in (4096, 8192, 16384)]
    return {"status": "requires_real_runs", "profile": plan["profile"], "candidates": variants,
            "acceptance": "identical weights/tokenizer/KV/MTP/context/concurrency; quality pass and no errors; compare TTFT/TPOT/throughput/VRAM with baseline before adoption"}

"""Architecture-gated selection of existing upstream kernels, never global patches.

Only Budian MX layers on SM89/SM120 with automatic backends enter this path.
Unsupported optional packages/configurations return to the original selector.
"""
import copy
import os

from .rtx_policy import kernel_candidates, worker_capability

# Current upstream removed this attribute together with the gfx942 INT4
# requantization path (only ``is_k3_situ_aiter`` remains).  Probe it instead of
# reading it directly so an upgraded engine degrades explicitly instead of
# raising ``AttributeError``.
INT4_GFX942_SYMBOL = "is_k3_situ_int4_gfx942"


def int4_gfx942_state(method):
    """Source-compat probe for the upstream INT4 GFX942 fast path.

    Returns ``{"present", "enabled", "reason"}``.  ``present=False`` means the
    installed upstream deleted the symbol, so the fast path is reported
    unavailable (``upstream_symbol_removed``) and never treated as enabled.
    """
    if not hasattr(method, INT4_GFX942_SYMBOL):
        return {"present": False, "enabled": None, "reason": "upstream_symbol_removed"}
    return {"present": True, "enabled": bool(getattr(method, INT4_GFX942_SYMBOL)),
            "reason": None}


def active_capability():
    try:
        cap = worker_capability()
    except ImportError:
        return None
    if cap is None:
        return None
    from vllm.config import get_current_vllm_config_or_none
    from vllm import envs
    if envs.VLLM_BATCH_INVARIANT:
        return None  # Determinism policies remain upstream-owned.
    config = get_current_vllm_config_or_none()
    parallel = getattr(config, "parallel_config", None)
    if getattr(parallel, "tensor_parallel_size", 1) > 1 and os.environ.get("BUDIAN_RTX_COHORT_CAPABILITY") != cap:
        return None  # Direct vLLM multi-GPU launch: do not guess remote cohorts.
    return cap


def make_mxfp4_method(moe):
    cap = active_capability()
    if cap is None or moe.moe_backend != "auto" or getattr(moe, "is_lora_enabled", False):
        return None
    from vllm import envs
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend, backend_to_kernel_cls,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Static
    batched = moe.moe_parallel_config.use_batched_activation_format
    activation_format = mk.FusedMoEActivationFormat.BatchedExperts if batched else mk.FusedMoEActivationFormat.Standard
    choices = {
        "marlin": ("marlin", Mxfp4MoeBackend.BATCHED_MARLIN if batched else Mxfp4MoeBackend.MARLIN),
        "b12x_bf16": ("b12x", Mxfp4MoeBackend.B12X_MXFP4_BF16),
        "flashinfer_cutlass_bf16": ("flashinfer_cutlass", Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16),
    }
    attempts = []
    for name in kernel_candidates(cap, "mxfp4_moe"):
        alias, backend = choices[name]
        try:
            classes = backend_to_kernel_cls(backend)
            for cls in classes:
                if cls.__name__ in envs.VLLM_DISABLED_KERNELS:
                    attempts.append({"candidate": name, "reason": "disabled by operator"})
                    continue
                # None explicitly preserves BF16 activations; no implicit A4/A8.
                supported, reason = cls.is_supported_config(cls, moe, kMxfp4Static, None, activation_format)
                if not supported:
                    attempts.append({"candidate": name, "reason": str(reason)})
                    continue
                local = copy.copy(moe)
                local.moe_backend = alias
                method = Mxfp4MoEMethod(local)
                # AITER SiTU or the (now removed) gfx942 INT4 requantization is
                # an upstream-owned path; leave it alone.
                if getattr(method, "is_k3_situ_aiter", False):
                    return None
                gfx942 = int4_gfx942_state(method)
                if gfx942["enabled"]:
                    return None
                # The alias constructor selects but does not allocate/repack
                # weights. Choose the already-validated BF16 variant before
                # create_weights, leaving its ordinary upstream lifecycle intact.
                method.mxfp4_backend, method.experts_cls = backend, cls
                # Backend-specific packed weights are not interchangeable.
                # The upstream IPC cache key omits this local policy.
                method.supports_pre_processed_weights = False
                selection = {"capability": cap, "candidate": name,
                             "activation": "BF16", "fallback_attempts": attempts}
                if not gfx942["present"]:
                    selection["upstream_compat"] = {
                        "symbol": INT4_GFX942_SYMBOL, "reason": gfx942["reason"],
                        "detail": "gfx942 INT4 fast path removed upstream; CUDA selection unaffected"}
                method.budian_architecture_selection = selection
                return method
        except (ImportError, NotImplementedError, ValueError) as exc:
            attempts.append({"candidate": name, "reason": type(exc).__name__})
    # Do not hide CUDA errors, OOM, or other RuntimeError as "unsupported".
    return None


def make_mxfp8_method(config, prefix):
    cap = active_capability()
    if cap is None:
        return None
    from vllm.model_executor.kernels.linear import _get_linear_backend
    if _get_linear_backend(quantization="mxfp8") != "auto":
        return None
    from .rtx_vllm_linear import ModelOptRtxMxfp8LinearMethod
    from vllm.model_executor.layers.quantization.modelopt import resolve
    spec, context, format_scheme = resolve("MXFP8", config, prefix)
    return ModelOptRtxMxfp8LinearMethod(spec, context, format_scheme)

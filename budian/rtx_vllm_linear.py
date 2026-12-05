"""Importable, loader-v2-compatible targeted MXFP8 method; no global reordering."""
from vllm import envs
from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.fusion.quant_activation import expose_input_quant_key
from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig

from .rtx_policy import kernel_candidates
from .rtx_kernels import active_capability


def qwen4_linear_support(weight_format, capability):
    """Advisory route for Qwen4 linear/PLE weights; never a kernel guarantee.

    This module only targets ModelOpt MXFP8 linear weights.  Qwen4 4-bit routes
    (ModelOpt NVFP4 / compressed-tensors W4A16) are owned by the checkpoint
    quantization path, not by this MXFP8 kernel selector, so they must not be
    presented as covered here.
    """
    if str(weight_format).upper() != "MXFP8":
        return {"supported": False,
                "reason": "rtx_mxfp8_linear_route_only_covers_mxfp8_weights",
                "pending_verification": True}
    if str(capability) not in {"8.9", "10.0", "10.1", "10.3", "12.0", "12.1"}:
        return {"supported": False,
                "reason": "capability_not_covered_by_rtx_linear_kernels",
                "pending_verification": False}
    return {"supported": True, "reason": "rtx_mxfp8_linear_candidate_unverified_on_qwen4",
            "pending_verification": True}


def choose_kernel(capability, config):
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import FlashInferCutlassMxfp8LinearKernel
    classes = {"marlin": MarlinMxfp8LinearKernel, "b12x": B12xMxfp8LinearKernel,
               "flashinfer_cutlass": FlashInferCutlassMxfp8LinearKernel}
    attempts = []
    for name in kernel_candidates(capability, "mxfp8_linear"):
        cls = classes[name]
        if cls.__name__ in envs.VLLM_DISABLED_KERNELS:
            attempts.append({"candidate": name, "reason": "disabled by operator"})
            continue
        try:
            supported, reason = cls.is_supported()
            if supported:
                supported, reason = cls.can_implement(config)
            if supported:
                return cls(config), {"capability": capability, "candidate": name, "fallback_attempts": attempts}
            attempts.append({"candidate": name, "reason": str(reason)})
        except (ImportError, NotImplementedError, ValueError) as exc:
            attempts.append({"candidate": name, "reason": type(exc).__name__})
    return None, {"capability": capability, "candidate": "original_upstream", "fallback_attempts": attempts}


@register_weight_loader_v2_supported_method
class ModelOptRtxMxfp8LinearMethod(ModelOptLinearMethod):
    @property
    def supports_pre_processed_weights(self):
        # Upstream cache fingerprints do not include our local kernel policy.
        # A cached CUTLASS scale layout must never be interpreted as b12x/Marlin.
        return False

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        cap = active_capability()
        if cap is None or getattr(layer, "is_bmm", False):
            return
        config = Mxfp8LinearLayerConfig(weight_shape=tuple(layer.weight.shape))
        kernel, report = choose_kernel(cap, config)
        if kernel is not None:
            # Weight parameters are allocated but not loaded/packed at this
            # stage. The chosen kernel performs its own upstream swizzle once.
            self.kernel = kernel
            # The base method already exposed its original kernel's key.
            # expose_input_quant_key only writes non-None keys, so switching
            # from CUTLASS to b12x/Marlin must explicitly remove the old key.
            if hasattr(layer, "_input_quant_key"):
                delattr(layer, "_input_quant_key")
            expose_input_quant_key(layer, kernel)
        self.budian_architecture_selection = report

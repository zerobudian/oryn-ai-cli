"""Importable quantization config for upstream worker serialization."""
from .vllm_plugin import validate_groups

import torch
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMxFp8Config, ModelOptMxFp8FusedMoE, build_linear_method,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8KVCacheMethod

class BudianMixedConfig(QuantizationConfig):
    def __init__(self, config):
        super().__init__()
        self.groups = validate_groups(config)
        self.mx8 = ModelOptMxFp8Config(True, None, [])
        # Cache quantization remains independent from weight storage.
        self.kv = Fp8Config(is_checkpoint_fp8_serialized=True)

    @classmethod
    def from_config(cls, config):
        return cls(config)

    @classmethod
    def get_name(cls):
        return "budian_mx"

    @classmethod
    def get_min_capability(cls):
        return 80

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def model_support(cls, model_type):
        """Whether this legacy MXFP8 plugin route applies to a model family.

        Qwen4's recipe owns its quantization: the checkpoint is official FP8 or a
        community FP4/W4A16 export, with online ``--quantization-config``.  This
        class hard-codes ModelOpt MXFP8 experts plus an FP8 KV method and knows
        nothing about Qwen4's QSA/linear-attention/PLE/MTP modules, so it must
        not be mounted for that target.
        """
        if model_type in {"qwen4_moe", "qwen4_moe_text"}:
            return {"supported": False,
                    "reason": "budian_mx_route_not_applicable_to_qwen4",
                    "pending_verification": False}
        return {"supported": True, "reason": "legacy_mxfp8_mixed_precision_route",
                "pending_verification": False}

    def get_quant_method(self, layer, prefix):
        group = self.groups.get(prefix)
        if isinstance(layer, Attention):
            if group:
                raise ValueError("map Q/K/V/O projection modules, not the attention-state module")
            return Fp8KVCacheMethod(self.kv)
        if isinstance(layer, RoutedExperts):
            if group is None:
                return UnquantizedFusedMoEMethod(layer.moe_config)
            if group["format"] == "MXFP4":
                from .rtx_kernels import make_mxfp4_method
                targeted = make_mxfp4_method(layer.moe_config)
                if targeted is not None:
                    return targeted
                return Mxfp4MoEMethod(layer.moe_config)
            return ModelOptMxFp8FusedMoE(self.mx8, layer.moe_config)
        if isinstance(layer, (LinearBase, ParallelLMHead)):
            if group is None:
                return UnquantizedLinearMethod()
            if group["format"] != "MXFP8":
                raise ValueError("MXFP4 linear is unsupported; select BF16 or MXFP8")
            from .rtx_kernels import make_mxfp8_method
            targeted = make_mxfp8_method(self.mx8, prefix)
            return targeted if targeted is not None else build_linear_method(self.mx8, "MXFP8", prefix)
        if group:
            raise ValueError(f"unsupported module type for explicit MX route: {prefix}")
        return None

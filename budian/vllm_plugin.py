"""vLLM general plugin: MX dispatch and a hash-gated CPU cost-method override.

Runtime prefixes are explicitly supplied by the conversion recipe, not inferred
from another Qwen model. This API targets the source commit in upstream-lock.json.
"""


def validate_groups(config):
    if config.get("schema") != 1 or not isinstance(config.get("runtime_groups"), dict):
        raise ValueError("unsupported budian_mx schema")
    for prefix, group in config["runtime_groups"].items():
        if not isinstance(prefix, str) or not prefix or not isinstance(group, dict) or group.get("format") not in {"MXFP4", "MXFP8"}:
            raise ValueError("invalid budian_mx runtime route")
    return config["runtime_groups"]


def register():
    # Import only inside vLLM; the class stays importable for spawned workers.
    from vllm.model_executor.layers.quantization import register_quantization_config
    from .vllm_quant import BudianMixedConfig
    register_quantization_config("budian_mx")(BudianMixedConfig)
    from .av_cpu import install
    BudianMixedConfig.oryn_av_cpu_policy = install()
    return BudianMixedConfig

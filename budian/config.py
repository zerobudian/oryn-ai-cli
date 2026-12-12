from dataclasses import asdict, dataclass, field
import json
import math
import os
import re
from pathlib import Path
import tempfile
from .constitutional_prompt import DEFAULT_SYSTEM_PROMPT, UTC_SLOT

CONTEXT_LIMIT = 384 * 1024
# The native ceiling is available through an explicit max_model_len.
NATIVE_CONTEXT_CEILING = 1_048_576

# Values accepted inside quantization_override.  They are the upstream online
# quantization shorthand names (vllm/config/quantization.py:_ONLINE_SHORTHANDS)
# plus their quant-key spellings; anything else is rejected instead of being
# forwarded to the engine as an unknown JSON token.
# EngramConfig fields (vllm/config/engram.py) Oryn may forward to
# ``--engram-config``.  The default injection only sets ``cpu_offload``; every
# other field stays an explicit operator choice, and unknown keys are rejected
# instead of being handed to the engine as an unknown JSON token.
ENGRAM_CONFIG_FIELDS = frozenset({"cpu_offload", "disk_offload", "embedding_across_dp",
                                  "dp_shared_memory", "use_thp"})
QUANTIZATION_OVERRIDE_KEYS = frozenset({"linear", "moe"})
QUANTIZATION_OVERRIDE_VALUES = frozenset({
    "fp8_per_tensor", "fp8_per_block", "fp8_per_channel", "fp8_per_token",
    "fp8_per_block_static", "fp8_per_block_dynamic", "fp8_per_channel_static",
    "int8_per_channel_static", "int8_per_channel_weight_only",
    "mxfp8", "mxfp4", "mxfp4_hadamard32",
    "nvfp4_per_token", "nvfp4_weight_only",
    "lut_b_moe",
})
# Upstream shorthand entries that only define one of linear/moe; forwarding
# them to the other field fails in QuantizationConfigArgs._coerce_spec.
_QUANTIZATION_OVERRIDE_FIELD_ONLY = {
    'mxfp4_hadamard32': 'linear', 'nvfp4_weight_only': 'linear',
    'nvfp4_per_token': 'moe', 'int8_per_channel_weight_only': 'moe',
    'lut_b_moe': 'moe',
}


def finite_number(value):
    """Numbers used as floats must be representable, including JSON integers."""
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


@dataclass
class Repository:
    provider: str = "auto"
    repo_id: str = ""
    revision: str = ""
    path: str = ""
    download_dir: str = "models"
    min_free_gib: float = 40
    checksums: dict[str, str] = field(default_factory=dict)
    modelscope_repo_id: str = ""
    modelscope_revision: str = ""
    modelscope_checksums: dict[str, str] = field(default_factory=dict)
    connectivity_timeout_seconds: float = 3.0


@dataclass
class Config:
    repository: Repository = field(default_factory=Repository)
    inference_backend: str = "auto"
    mlx_memory_limit_gib: float | None = None
    mlx_cache_limit_mib: int = 256
    mlx_prefill_step_size: int = 512
    host: str = "127.0.0.1"
    port: int = 6006
    backend_port: int = 8001
    dashboard_port: int | None = 8008
    dashboard_host: str = '127.0.0.1'
    served_model_name: str = "budian"
    model_identity: str = "custom"
    system_prompt_enabled: bool = True
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    api_compatibility: str = "compatible"
    verification_mode: str = "standard"
    enable_auto_tool_choice: bool = True
    tool_call_parser: str | None = "auto"
    reasoning_parser: str | None = "auto"
    max_model_len: int = 32768
    auto_fit_context: bool = False
    max_num_seqs: int = 4
    adaptive_admission: bool = True
    admission_max_concurrency: int | None = None
    responses_fragment_buffering: bool = True
    admission_queue_size: int = 32
    admission_queue_timeout_seconds: float = 30
    admission_token_budget: int | None = None
    admission_token_counting: str = 'auto'
    admission_cooldown_seconds: float = 5
    admission_metrics_stale_seconds: float = 15
    admission_kv_high_watermark: float = .9
    admission_kv_low_watermark: float = .65
    admission_target_ttft_seconds: float = 5
    admission_long_prompt_tokens: int = 8192
    admission_long_concurrency: int = 1
    admission_aging_seconds: float = 10
    admission_tokenize_timeout_seconds: float = 2
    tensor_parallel_size: int = 1
    serving_mode: str = 'standard'
    gpu_memory_utilization: float | None = None
    kv_cache_dtype: str = "auto"
    indexer_kv_dtype: str | None = None
    trust_remote_code: bool | None = None
    disable_flashinfer_autotune: bool | None = None
    vllm_rust_frontend: bool | None = None
    retention: str = "zdr"
    kv_retention_enabled: bool = True
    cache_ttl_seconds: int = 600
    cache_pressure_threshold: float = 0.95
    api_key_env: str = "BUDIAN_API_KEY"
    request_timeout_seconds: int = 3600
    max_body_bytes: int = 32 * 1024 * 1024
    max_output_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95
    vision_enabled: bool = False
    vision_max_images: int = 8
    vision_max_image_bytes: int = 16 * 1024 * 1024
    vision_max_image_pixels: int = 20_000_000
    vision_max_total_pixels: int = 40_000_000
    vision_max_videos: int = 4
    vision_max_video_bytes: int = 8 * 1024 * 1024
    vision_max_total_video_bytes: int = 16 * 1024 * 1024
    mtp_enabled: bool | None = None
    mtp_draft_tokens: int | None = None
    mtp_index_share: bool | None = None
    mtp_adaptive_verification: bool = True
    mtp_nonblocking_confidence_copy: bool = False
    mtp_cpu_cost_optimization: bool = True
    mtp_profile_context_len: int | None = None
    cpu_kv_cache_gib: float | None = 0
    host_ram_reserve_gib: float | None = None
    gpu_kv_cycle_seconds: int = 600
    host_kv_cycle_seconds: int = 1800
    session_kv_mode: str = "off"
    evidence_path: str = "evidence.json"
    state_dir: str = ".budian"
    safety_url: str | None = None
    safety_timeout_seconds: float = 0.25
    safety_timeout_action: str = "allow"
    cache_reset_timeout_seconds: float = 10
    load_timeout_seconds: int = 1800
    shutdown_timeout_seconds: int = 30
    backend_restart_limit: int = 3
    dashboard_restart_limit: int = 3
    backend_health_interval_seconds: float = 5
    backend_health_timeout_seconds: float = 2
    backend_health_failures: int = 3
    performance_log_interval_seconds: float = 30
    performance_profile: str = "auto"
    rtx_architecture_optimization: bool = True
    activation_dtype: str = "bfloat16"
    cuda_runtime_ceiling: str = "13.0"
    chunked_prefill: bool | None = None
    max_num_batched_tokens: int | None = None
    enforce_eager: bool | None = None
    cudagraph_capture_sizes: list[int] | None = None
    attention_backend: str | None = None
    moe_backend: str = "auto"
    quantization_override: dict | None = None
    # Explicit ``--engram-config`` object.  ``None`` means "use the target
    # default" (host CPU offload for declared PLE/Engram layers).
    engram_config: dict | None = None
    safety_backend: str = "disabled"
    safety_model_path: str = "models/decision/待配置"
    safety_base_path: str = "models/decision/qwen3-0.6b"
    safety_device: str = "cpu"
    safety_max_state_tokens: int = 2048
    safety_deny_threshold: float = 0.8

    def validate(self):
        if not isinstance(self.model_identity, str) or self.model_identity not in {'oryn', 'custom'}:
            raise ValueError('model_identity must be oryn or custom')
        if type(self.system_prompt_enabled) is not bool or not isinstance(self.system_prompt, str):
            raise ValueError('system prompt settings require a boolean switch and text')
        try:
            prompt_bytes = self.system_prompt.encode('utf-8')
        except UnicodeEncodeError:
            raise ValueError('system prompt must be valid Unicode') from None
        if len(prompt_bytes) > 32768:
            raise ValueError('system prompt exceeds 32768 UTF-8 bytes')
        if self.system_prompt.count(UTC_SLOT) > 1:
            raise ValueError('system prompt can contain the UTC placeholder at most once')
        if self.system_prompt_enabled and not self.system_prompt.strip():
            raise ValueError('set a nonempty system prompt before enabling it')
        if self.safety_backend == 'openjev_06':
            raise ValueError('OpenJEV has been removed; set safety_backend to disabled in the configuration file')
        if self.mtp_enabled is not None and type(self.mtp_enabled) is not bool:
            raise ValueError('mtp_enabled must be boolean or null (auto)')
        if type(self.kv_retention_enabled) is not bool:
            raise ValueError('kv_retention_enabled must be boolean')
        if self.cpu_kv_cache_gib != 0 and not self.kv_retention_enabled:
            raise ValueError('CPU KV offload requires enabled KV retention')
        if self.session_kv_mode not in {'off', 'observe', 'enforce'}:
            raise ValueError('session_kv_mode must be off, observe or enforce')
        if self.session_kv_mode != 'off':
            if self.cpu_kv_cache_gib == 0:
                raise ValueError('session KV requires an enabled CPU KV pool')
            if not self.kv_retention_enabled:
                raise ValueError('session KV requires KV retention')
        if self.retention in ('zdr', 'kv') and self.safety_backend != 'disabled':
            raise ValueError('ZDR mode cannot enable the safety module')
        if self.admission_max_concurrency is not None and (type(self.admission_max_concurrency) is not int or
                type(self.max_num_seqs) is not int or not 1 <= self.admission_max_concurrency <= self.max_num_seqs):
            raise ValueError('admission_max_concurrency must be null or within max_num_seqs')
        if self.serving_mode not in ('standard', 'ultra'):
            raise ValueError('serving_mode must be standard or ultra')
        if self.serving_mode == 'ultra' and self.safety_backend != 'disabled':
            raise ValueError('Ultra mode cannot enable the safety module')
        if (not finite_number(self.performance_log_interval_seconds) or
                not 0 <= self.performance_log_interval_seconds <= 3600):
            raise ValueError('performance_log_interval_seconds must be from 0 to 3600; 0 disables logging')
        import ipaddress
        if not isinstance(self.dashboard_host, str):
            raise ValueError('dashboard_host must be an IP address')
        try:
            ipaddress.ip_address(self.dashboard_host)
        except ValueError:
            raise ValueError('dashboard_host must be an IP address') from None
        if self.dashboard_port is not None and (type(self.dashboard_port) is not int or
                not 1 <= self.dashboard_port <= 65535 or self.dashboard_port in (self.port, self.backend_port)):
            raise ValueError('dashboard_port must be null or a distinct port from 1 to 65535')
        if type(self.backend_restart_limit) is not int or not 0 <= self.backend_restart_limit <= 10:
            raise ValueError('backend_restart_limit must be an integer from 0 to 10')
        if type(self.dashboard_restart_limit) is not int or not 0 <= self.dashboard_restart_limit <= 10:
            raise ValueError('dashboard_restart_limit must be an integer from 0 to 10')
        if type(self.backend_health_failures) is not int or not 1 <= self.backend_health_failures <= 10:
            raise ValueError('backend_health_failures must be an integer from 1 to 10')
        for name in ('backend_health_interval_seconds', 'backend_health_timeout_seconds'):
            value = getattr(self, name)
            if not finite_number(value) or not 0 < value <= 300:
                raise ValueError(f'{name} must be finite and in (0, 300]')
        from .cuda_compat import version
        version(self.cuda_runtime_ceiling, ceiling=True)
        if type(self.adaptive_admission) is not bool:
            raise ValueError('adaptive_admission must be boolean')
        if type(self.auto_fit_context) is not bool:
            raise ValueError('auto_fit_context must be boolean')
        if type(self.responses_fragment_buffering) is not bool:
            raise ValueError('responses_fragment_buffering must be boolean')
        if not isinstance(self.admission_token_counting, str) or self.admission_token_counting not in {'auto', 'exact', 'estimate'}:
            raise ValueError('admission_token_counting must be auto, exact or estimate')
        if (not all(finite_number(v) for v in (self.admission_kv_low_watermark, self.admission_kv_high_watermark)) or
                not 0 <= self.admission_kv_low_watermark < self.admission_kv_high_watermark <= 1):
            raise ValueError('admission KV watermarks require 0 <= low < high <= 1')
        for name, low, high in (('admission_queue_size', 0, 1024), ('admission_long_prompt_tokens', 1, CONTEXT_LIMIT),
                                ('admission_long_concurrency', 1, 64)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{name} must be an integer in {low}..{high}')
        for name, high in (('admission_queue_timeout_seconds', 3600), ('admission_cooldown_seconds', 300),
                           ('admission_metrics_stale_seconds', 600), ('admission_target_ttft_seconds', 3600),
                           ('admission_aging_seconds', 3600), ('admission_tokenize_timeout_seconds', 30)):
            value = getattr(self, name)
            if not finite_number(value) or not 0 < value <= high:
                raise ValueError(f'{name} must be finite and in (0, {high}]')
        if self.admission_token_budget is not None and (type(self.admission_token_budget) is not int or
                not 1 <= self.admission_token_budget <= CONTEXT_LIMIT * 64):
            raise ValueError(f'admission_token_budget must be 1..{CONTEXT_LIMIT * 64} or null')
        for name, maximum in (('vision_max_images', 64), ('vision_max_image_bytes', 256 * 1024 * 1024),
                              ('vision_max_image_pixels', 1_000_000_000), ('vision_max_total_pixels', 2_000_000_000),
                              ('vision_max_videos', 64), ('vision_max_video_bytes', 256 * 1024 * 1024),
                              ('vision_max_total_video_bytes', 512 * 1024 * 1024)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f'{name} must be an integer in 1..{maximum}')
        if not isinstance(self.inference_backend, str) or self.inference_backend not in {'auto', 'vllm', 'mlx'}:
            raise ValueError('inference_backend must be auto, vllm or mlx')
        if self.mlx_memory_limit_gib is not None and (not finite_number(self.mlx_memory_limit_gib) or self.mlx_memory_limit_gib <= 0):
            raise ValueError('mlx_memory_limit_gib must be a finite positive number or null')
        if type(self.mlx_cache_limit_mib) is not int or not 0 <= self.mlx_cache_limit_mib <= 65536:
            raise ValueError('mlx_cache_limit_mib must be an integer in 0..65536')
        if type(self.mlx_prefill_step_size) is not int or not 1 <= self.mlx_prefill_step_size <= 8192:
            raise ValueError('mlx_prefill_step_size must be an integer in 1..8192')
        for name in ('mtp_nonblocking_confidence_copy', 'mtp_cpu_cost_optimization'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be boolean')
        if self.mtp_nonblocking_confidence_copy and not (self.mtp_enabled and self.mtp_adaptive_verification):
            raise ValueError('nonblocking confidence copy requires enabled adaptive MTP')
        for name in ('gpu_kv_cycle_seconds', 'host_kv_cycle_seconds'):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= 3600:
                raise ValueError(f'{name} must be an integer in 1..3600')
        if self.host_kv_cycle_seconds < self.gpu_kv_cycle_seconds:
            raise ValueError('host KV cycle must be at least the GPU cycle')
        for name in ('cpu_kv_cache_gib', 'host_ram_reserve_gib'):
            value = getattr(self, name)
            if value is None:
                continue
            if type(value) not in {int, float} or not finite_number(value) or value < 0:
                raise ValueError(f'{name} must be a finite nonnegative number')
        if self.cpu_kv_cache_gib is None and self.verification_mode == 'verified':
            raise ValueError('verified mode requires a fixed CPU KV pool size to bind acceptance evidence')
        if not isinstance(self.repository, Repository):
            raise ValueError("repository must be a Repository object")
        for obj, fields in ((self, ("host", "served_model_name", "api_key_env", "evidence_path", "state_dir", "retention", "kv_cache_dtype",
                                   "safety_model_path", "safety_base_path", "api_compatibility", "verification_mode", "safety_timeout_action",
                                   "performance_profile", "activation_dtype", "safety_backend", "moe_backend")),
                            (self.repository, ("provider", "download_dir"))):
            for name in fields:
                if not isinstance(getattr(obj, name), str) or not getattr(obj, name):
                    raise ValueError(f"{name} must be a nonempty string")
        for obj, fields in ((self, ("temperature", "top_p", "safety_timeout_seconds", "cache_reset_timeout_seconds", "cache_pressure_threshold")),
                            (self.repository, ("min_free_gib",))):
            for name in fields:
                if type(getattr(obj, name)) not in {int, float}:
                    raise ValueError(f"{name} must be numeric")
        for name in ("port", "backend_port", "max_model_len", "max_num_seqs", "tensor_parallel_size",
                     "cache_ttl_seconds", "request_timeout_seconds", "max_body_bytes", "max_output_tokens",
                     "load_timeout_seconds", "shutdown_timeout_seconds"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        for name in ("vision_enabled", "mtp_adaptive_verification", "enable_auto_tool_choice", "rtx_architecture_optimization"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        # Optional engine overrides: null keeps the model profile's declared
        # default; a value forces it on or off.
        for name in ("mtp_index_share", "trust_remote_code", "disable_flashinfer_autotune", "vllm_rust_frontend"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{name} must be boolean or null")
        if not finite_number(self.repository.min_free_gib) or self.repository.min_free_gib < 0:
            raise ValueError("invalid disk reserve")
        if self.repository.provider not in {"auto", "local", "huggingface", "modelscope"}:
            raise ValueError("repository.provider: auto / local / huggingface / modelscope")
        for name in ("repo_id", "revision", "path", "modelscope_repo_id", "modelscope_revision"):
            if not isinstance(getattr(self.repository, name), str):
                raise ValueError(f"repository.{name} must be a string; empty means not configured")
        timeout = self.repository.connectivity_timeout_seconds
        if type(timeout) not in {int, float} or not finite_number(timeout) or not 0 < timeout <= 30:
            raise ValueError("repository.connectivity_timeout_seconds must be (0, 30]")
        if self.api_compatibility not in {"compatible", "strict"} or self.verification_mode not in {"standard", "verified"}:
            raise ValueError("api_compatibility: compatible/strict; verification_mode: standard/verified")
        for name in ("tool_call_parser", "reasoning_parser"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_]+", value)):
                raise ValueError(f"{name} must be a parser name or null")
        if self.indexer_kv_dtype is not None and (not isinstance(self.indexer_kv_dtype, str) or
                                                  not re.fullmatch(r"[A-Za-z0-9_]+", self.indexer_kv_dtype)):
            raise ValueError("indexer_kv_dtype must be a dtype token (e.g. fp8, bf16, auto) or null")
        for name in ("checksums", "modelscope_checksums"):
            values = getattr(self.repository, name)
            if not isinstance(values, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for k, v in values.items()):
                raise ValueError(f"repository.{name} must map file names to lowercase SHA256 values")
        if not 1 <= self.max_model_len <= NATIVE_CONTEXT_CEILING:
            raise ValueError(f"max_model_len must be 1..{NATIVE_CONTEXT_CEILING}")
        override = self.quantization_override
        if override is not None:
            if type(override) is not dict or not override:
                raise ValueError('quantization_override must be null or a nonempty object of linear/moe tokens')
            for key, value in override.items():
                if key not in QUANTIZATION_OVERRIDE_KEYS:
                    raise ValueError(f'quantization_override keys must be linear or moe, got {key!r}')
                if not isinstance(value, str) or value not in QUANTIZATION_OVERRIDE_VALUES:
                    raise ValueError(f'quantization_override[{key}] must be a known quantization token: ' +
                                     ', '.join(sorted(QUANTIZATION_OVERRIDE_VALUES)))
                field = _QUANTIZATION_OVERRIDE_FIELD_ONLY.get(value)
                if field is not None and key != field:
                    raise ValueError(f'quantization_override token {value!r} is supported only for {field}')
        engram = self.engram_config
        if engram is not None:
            if not isinstance(engram, dict):
                raise ValueError('engram_config must be null or a JSON object')
            unknown = set(engram) - ENGRAM_CONFIG_FIELDS
            if unknown:
                raise ValueError('engram_config keys must be one of ' +
                                 ', '.join(sorted(ENGRAM_CONFIG_FIELDS)) +
                                 f'; got {sorted(unknown)}')
            for name in sorted(set(engram) - {'dp_shared_memory'}):
                if type(engram[name]) is not bool:
                    raise ValueError(f'engram_config.{name} must be boolean')
            if 'dp_shared_memory' in engram and engram['dp_shared_memory'] is not None \
                    and type(engram['dp_shared_memory']) is not bool:
                raise ValueError('engram_config.dp_shared_memory must be boolean or null')
            # Mirror the upstream EngramConfig cross-field rules so a bad object
            # is rejected here instead of failing engine startup.
            cpu_offload = engram.get('cpu_offload', True)
            if engram.get('dp_shared_memory') and not cpu_offload:
                raise ValueError('engram_config.dp_shared_memory requires cpu_offload=true')
            if engram.get('use_thp') and (not cpu_offload or engram.get('dp_shared_memory')):
                raise ValueError('engram_config.use_thp requires cpu_offload=true without dp_shared_memory')
        if not 1 <= self.max_num_seqs <= 64 or not 1 <= self.tensor_parallel_size <= 1024:
            raise ValueError("invalid concurrency / tensor parallel size")
        if self.gpu_memory_utilization is not None and (not finite_number(self.gpu_memory_utilization) or not 0 < self.gpu_memory_utilization < 1):
            raise ValueError("gpu_memory_utilization must be between 0 and 1")
        if self.kv_cache_dtype not in {"auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4"}:
            raise ValueError("BF16 KV uses auto with --dtype bfloat16; MXFP8 is not FP8 KV; "
                             "NVFP4 KV is only declared by targets whose upstream recipe mounts it")
        # fp8_e5m2 stays loadable for legacy checkpoints: the model family is not
        # resolvable here, and dropping it would reject existing configurations.
        # Qwen4's QSA KV whitelist stops at fp8_e4m3, so the runtime falls back to
        # fp8 for that target and records the policy in the preflight evidence
        # instead of failing at engine start.
        if self.kv_cache_dtype == "bfloat16" and self.activation_dtype != "bfloat16":
            raise ValueError("explicit BF16 KV requires bfloat16 activation in this vLLM backend")
        if self.retention not in {"zdr", "data_retention", "kv", "logs_and_kv"}:
            raise ValueError("retention: zdr / data_retention (legacy aliases: kv / logs_and_kv)")
        if not 1 <= self.cache_ttl_seconds <= 3600:
            raise ValueError("cache TTL must be 1..3600 seconds")
        if not finite_number(self.cache_pressure_threshold) or not 0 < self.cache_pressure_threshold <= 1:
            raise ValueError("cache_pressure_threshold must be (0, 1]")
        if not all(1 <= x <= 65535 for x in (self.port, self.backend_port)) or self.port == self.backend_port:
            raise ValueError("invalid or conflicting ports")
        if (not 1 <= self.request_timeout_seconds <= 86400 or not 1024 <= self.max_body_bytes <= 1024**3
                or not 1 <= self.max_output_tokens <= 131072):
            raise ValueError("invalid request limits")
        if not finite_number(self.temperature) or not finite_number(self.top_p) or not 0 <= self.temperature <= 2 or not 0 < self.top_p <= 1:
            raise ValueError("invalid sampling defaults")
        if self.safety_url:
            raise ValueError("safety_url is retired: select an in-process safety_backend")
        if self.safety_timeout_action not in {"allow", "reject"}:
            raise ValueError("safety_timeout_action must be allow or reject")
        if self.performance_profile not in {"auto", "portable", "ada", "blackwell_sm100", "blackwell_sm120"}:
            raise ValueError("invalid performance_profile")
        if self.activation_dtype not in {"auto", "bfloat16", "half", "float32"}:
            raise ValueError("invalid activation_dtype")
        for name in ("chunked_prefill", "enforce_eager"):
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean or null")
        sizes = self.cudagraph_capture_sizes
        if sizes is not None and (not isinstance(sizes, list) or not sizes or any(type(n) is not int or not 1 <= n <= 131072 for n in sizes) or sizes != sorted(set(sizes))):
            raise ValueError("cudagraph_capture_sizes must be sorted unique positive sizes or null")
        if self.max_num_batched_tokens is not None and (type(self.max_num_batched_tokens) is not int or not 1 <= self.max_num_batched_tokens <= 131072):
            raise ValueError("max_num_batched_tokens must be 1..131072 or null")
        for name in ("attention_backend", "moe_backend"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value or not value.replace("_", "").isalnum()):
                raise ValueError(f"invalid {name}")
        # Hardware-adaptive MoE backends (deep_gemm_mega_moe / flashinfer_b12x /
        # b12x) are token-shaped and validated here; the adaptive policy itself
        # lives in optimization.resolve and never overrides an explicit value.
        if self.safety_backend not in {"disabled", "decider_08"}:
            raise ValueError("invalid local safety_backend")
        if self.safety_device != "cpu" and not (isinstance(self.safety_device, str) and self.safety_device.startswith("cuda:") and self.safety_device[5:].isdigit()):
            raise ValueError("safety_device must be cpu or cuda:<logical index>")
        if type(self.safety_max_state_tokens) is not int or not 1 <= self.safety_max_state_tokens <= 32768:
            raise ValueError("invalid safety_max_state_tokens")
        if type(self.safety_deny_threshold) not in {int, float} or not finite_number(self.safety_deny_threshold) or not 0.5 <= self.safety_deny_threshold <= 1:
            raise ValueError("invalid safety_deny_threshold")
        if (not finite_number(self.safety_timeout_seconds) or not 0 < self.safety_timeout_seconds <= 60
                or not finite_number(self.cache_reset_timeout_seconds) or not 0 < self.cache_reset_timeout_seconds <= 60
                or not 1 <= self.load_timeout_seconds <= 7200 or not 1 <= self.shutdown_timeout_seconds <= 120):
            raise ValueError("invalid operation timeout")
        if (not self.api_key_env or
                (self.mtp_draft_tokens is not None and (type(self.mtp_draft_tokens) is not int or
                                                        not 1 <= self.mtp_draft_tokens <= 8))):
            raise ValueError("invalid authentication or MTP settings")
        if self.mtp_profile_context_len is not None and (type(self.mtp_profile_context_len) is not int or not 1 <= self.mtp_profile_context_len <= self.max_model_len):
            raise ValueError("mtp_profile_context_len must fit max_model_len or be null")
        if self.mtp_enabled and self.mtp_adaptive_verification and self.enforce_eager:
            raise ValueError("adaptive MTP requires CUDA graphs; disable adaptive verification to use enforce_eager")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env):
            raise ValueError("api_key_env must be a valid environment variable name")
        return self

    def save(self, path):
        target = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=target.resolve().parent, delete=False, encoding="utf-8") as f:
                temporary = f.name
                f.write(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, target)
        finally:
            if temporary and Path(temporary).exists():
                Path(temporary).unlink()


def load(path):
    p = Path(path).resolve()
    raw = json.loads(p.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("repository", {}), dict):
        raise ValueError("config and repository must be JSON objects")
    raw["repository"] = Repository(**raw.get("repository", {}))
    config = Config(**raw).validate()
    # Every path is relative to the config, independent of shell working directory.
    for name in ("path", "download_dir"):
        value = getattr(config.repository, name)
        if value:
            setattr(config.repository, name, str((p.parent / value).resolve()))
    config.state_dir = str((p.parent / config.state_dir).resolve())
    config.evidence_path = str((p.parent / config.evidence_path).resolve())
    config.safety_model_path = str((p.parent / config.safety_model_path).resolve())
    config.safety_base_path = str((p.parent / config.safety_base_path).resolve())
    return config

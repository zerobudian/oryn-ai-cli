"""Declared model profiles: architecture facts from checkpoint metadata only.

A profile is built exclusively from a checkpoint's own ``config.json`` fields
plus, for a named upstream target, the serving defaults that upstream
publishes.  Nothing is inferred from parameter counts, tensor names, file
sizes or benchmarks: fields that are not declared stay absent (``None``) and
helpers say what they cannot compute.

Geometry helpers return byte estimates with an explicit scope note.  They are
arithmetic over declared fields, not measurements, and never claim that a
kernel, quantization format or speedup has been validated.
"""
from dataclasses import dataclass, field, asdict
import math
from pathlib import Path

FULL_ATTENTION = "full_attention"
LINEAR_ATTENTION = "linear_attention"


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _optional_positive_int(value, name):
    if value is None:
        return None
    return _positive_int(value, name)


def _optional_number(value, name):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number or null")
    return float(value)


def _optional_str(value, name):
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string or null")
    return value


def _string_tuple(value, name):
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{name} must be a list of nonempty strings")
    return tuple(value)


def _number_tuple(value, name):
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or any(
            type(item) not in (int, float) or not math.isfinite(item) for item in value):
        raise ValueError(f"{name} must be a list of finite numbers")
    return tuple(value)


@dataclass
class EngineDefaults:
    """Serving defaults the model's upstream recipe mounts.

    ``source`` records where each default came from.  A default is a starting
    point, not proof that this checkout's engine version accepts it; preflight
    must still validate the installed engine.
    """
    trust_remote_code: bool = False
    enable_prefix_caching: bool = True
    max_model_len_auto: bool = True
    kv_cache_dtype: str | None = None
    indexer_kv_dtype: str | None = None
    disable_flashinfer_autotune: bool = False
    tool_call_parser: str | None = None
    reasoning_parser: str | None = None
    speculative: dict | None = None
    environment: dict = field(default_factory=dict)
    gpu_weight_bytes: int | None = None
    host_ngram_bytes: int | None = None
    required_engine_commit: str = ""
    required_engine_image: str = ""
    engine_state: str = ""
    source: str = ""

    def as_dict(self):
        return asdict(self)


@dataclass
class ModelProfile:
    name: str
    repo_id: str
    architectures: tuple = ()
    model_type: str = ""
    text_model_type: str = ""
    hidden_size: int = 0
    num_hidden_layers: int = 0
    layer_types: tuple = ()
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    head_dim: int = 0
    max_position_embeddings: int = 0
    vocab_size: int = 0
    moe: bool = False
    num_experts: int | None = None
    experts_per_token: int | None = None
    moe_intermediate_size: int | None = None
    shared_expert_intermediate_size: int | None = None
    mtp_layers: int = 0
    mtp_hybrid: bool = False
    vision: bool = False
    vision_layers: int | None = None
    vision_hidden_size: int | None = None
    partial_rotary_factor: float | None = None
    rope_theta: float | None = None
    mrope_sections: tuple = ()
    linear_attention: dict | None = None
    sparse_indexer: dict | None = None
    ple_layers: tuple = ()
    ple_embedding_dtype: str | None = None
    ple_table_elements: int | None = None
    quantization: str | None = None
    engine: EngineDefaults | None = None
    declaration: str = "checkpoint_config"
    facts_source: str = ""

    # ---- declared geometry -------------------------------------------------
    @property
    def hybrid(self):
        return bool(self.linear_attention_layers and self.full_attention_layers)

    @property
    def full_attention_layers(self):
        return sum(1 for layer in self.layer_types if layer == FULL_ATTENTION)

    @property
    def linear_attention_layers(self):
        return sum(1 for layer in self.layer_types if layer == LINEAR_ATTENTION)

    @property
    def native_context(self):
        return self.max_position_embeddings or None

    def as_dict(self):
        value = asdict(self)
        value["full_attention_layers"] = self.full_attention_layers
        value["linear_attention_layers"] = self.linear_attention_layers
        value["hybrid"] = self.hybrid
        value["native_context"] = self.native_context
        return value

    @property
    def engram(self):
        """Whether the checkpoint declares PLE / Engram lookup layers."""
        return bool(self.ple_layers)

    # ---- geometry helpers (declared-field arithmetic, not measurements) ----
    def ngram_host_bytes(self, embedding_dtype=None, element_bytes=None):
        """Host-memory footprint of the declared n-gram / PLE table.

        The table is a *lookup* parameter, not a computed weight: vLLM keeps it
        in host memory (``EngramConfig.cpu_offload`` defaults to True) and reads
        rows per forward.  Sizes are arithmetic over declared elements and a
        storage factor; they are estimates, not measurements.
        """
        if not self.ple_table_elements:
            return None
        dtype = embedding_dtype or self.ple_embedding_dtype or "bfloat16"
        factors = {"bfloat16": 2.0, "bf16": 2.0, "float16": 2.0,
                   "float8_e4m3fn": 1.0, "fp8": 1.0,
                   # 4-bit values plus one E4M3 scale per 16 elements.
                   "nvfp4": 0.5625}
        if element_bytes is not None:
            factor = float(_positive_int(element_bytes, "element bytes"))
            source = "explicit element_bytes"
        elif dtype in factors:
            factor = factors[dtype]
            source = "declared ple_embedding_dtype"
        else:
            raise ValueError(f"unknown n-gram embedding dtype {dtype!r}")
        return {
            "elements": self.ple_table_elements,
            "embedding_dtype": dtype,
            "element_bytes": factor,
            "host_bytes": int(self.ple_table_elements * factor),
            "scope": ("host-resident n-gram/PLE lookup table only; excludes CUDA "
                      "buffers and per-forward staging, and qwen4 PLE layers may "
                      "declare their dtype in the checkpoint"),
            "source": source,
        }

    def kv_geometry(self, element_bytes):
        """Per-token KV cache for the full-attention layers only."""
        element_bytes = _positive_int(element_bytes, "kv element bytes")
        if not self.layer_types:
            raise ValueError("layer types are not declared; KV geometry cannot be computed")
        full = self.full_attention_layers
        if not full:
            raise ValueError("no full-attention layers are declared")
        for name in ("num_key_value_heads", "head_dim"):
            _positive_int(getattr(self, name), name)
        per_token = 2 * full * self.num_key_value_heads * self.head_dim * element_bytes
        return {
            "full_attention_layers": full,
            "linear_attention_layers": self.linear_attention_layers,
            "kv_bytes_per_token_per_sequence": per_token,
            "element_bytes": element_bytes,
            "scope": ("arithmetic over declared layer_types/kv heads/head_dim; "
                      "excludes block/page padding, indexer caches and recurrent state"),
        }

    def linear_state_estimate(self, element_bytes=4):
        """Per-sequence recurrent state for declared linear-attention layers.

        Gated DeltaNet keeps a conv window plus a recurrent matrix per layer;
        both are constant per sequence, so they are reported separately from
        the growing KV cache.  Returns ``None`` when the fields are not fully
        declared; the formula is an estimate, not an engine measurement.
        """
        declared = self.linear_attention or {}
        layers = self.linear_attention_layers
        keys = ("linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
                "linear_value_head_dim", "linear_conv_kernel_dim")
        if not layers or any(type(declared.get(name)) is not int or declared[name] < 1 for name in keys):
            return None
        element_bytes = _positive_int(element_bytes, "state element bytes")
        key_channels = 2 * declared["linear_num_key_heads"] * declared["linear_key_head_dim"]
        conv_channels = key_channels + declared["linear_num_value_heads"] * declared["linear_value_head_dim"]
        conv_elements = conv_channels * max(0, declared["linear_conv_kernel_dim"] - 1)
        recurrent_elements = (declared["linear_num_value_heads"] * declared["linear_key_head_dim"]
                             * declared["linear_value_head_dim"])
        per_layer = (conv_elements + recurrent_elements) * element_bytes
        return {
            "linear_attention_layers": layers,
            "conv_elements_per_layer": conv_elements,
            "recurrent_elements_per_layer": recurrent_elements,
            "bytes_per_sequence": layers * per_layer,
            "element_bytes": element_bytes,
            "scope": "estimate from declared GDN fields; engine layout and padding may differ",
        }


def _text_config(config):
    if not isinstance(config, dict):
        raise ValueError("model config must be an object")
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("text_config must be an object")
    return text


def from_model_config(config, *, name="", repo_id="", engine=None, declaration="checkpoint_config",
                      facts_source=""):
    """Build a profile from a checkpoint config; reject undeclared/ambiguous facts."""
    text = _text_config(config)
    hidden = _positive_int(text.get("hidden_size"), "hidden_size")
    layers = _positive_int(text.get("num_hidden_layers"), "num_hidden_layers")
    heads = _positive_int(text.get("num_attention_heads"), "num_attention_heads")
    kv_heads = _positive_int(text.get("num_key_value_heads"), "num_key_value_heads")
    head_dim = text.get("head_dim")
    if head_dim is None:
        if hidden % heads:
            raise ValueError("head_dim is not declared and hidden_size is not divisible by num_attention_heads")
        head_dim = hidden // heads
    head_dim = _positive_int(head_dim, "head_dim")
    layer_types = _string_tuple(text.get("layer_types"), "layer_types")
    if layer_types and len(layer_types) != layers:
        raise ValueError("layer_types length does not match num_hidden_layers")
    if layer_types and any(item not in (FULL_ATTENTION, LINEAR_ATTENTION) for item in layer_types):
        raise ValueError("layer_types must be full_attention or linear_attention")

    num_experts = text.get("num_experts")
    moe = False
    experts_per_token = moe_intermediate = shared_expert = None
    if num_experts is not None:
        num_experts = _positive_int(num_experts, "num_experts")
        if num_experts > 1:
            moe = True
            experts_per_token = _positive_int(text.get("num_experts_per_tok"), "num_experts_per_tok")
            if experts_per_token > num_experts:
                raise ValueError("num_experts_per_tok exceeds num_experts")
            moe_intermediate = _optional_positive_int(text.get("moe_intermediate_size"), "moe_intermediate_size")
            shared_expert = _optional_positive_int(text.get("shared_expert_intermediate_size"),
                                                   "shared_expert_intermediate_size")
        else:
            num_experts = None

    mtp = text.get("mtp") if isinstance(text.get("mtp"), dict) else {}
    mtp_layers = _optional_positive_int(text.get("mtp_num_hidden_layers"), "mtp_num_hidden_layers")
    if mtp_layers is None:
        mtp_layers = _optional_positive_int(mtp.get("num_hidden_layers"), "mtp.num_hidden_layers")
    mtp_hybrid = mtp.get("hybrid") is True

    vision_config = config.get("vision_config") if isinstance(config, dict) else None
    vision = isinstance(vision_config, dict)
    vision_layers = _optional_positive_int(vision_config.get("depth"), "vision_config.depth") if vision else None
    vision_hidden = _optional_positive_int(vision_config.get("hidden_size"),
                                           "vision_config.hidden_size") if vision else None

    rope = text.get("rope_parameters") if isinstance(text.get("rope_parameters"), dict) else {}
    mrope = rope.get("mrope_section")
    if mrope is None:
        mrope = text.get("mrope_section")
    mrope_sections = _number_tuple(mrope, "mrope_section")

    declared_linear = {key: text[key] for key in (
        "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
        "linear_value_head_dim", "linear_conv_kernel_dim", "mamba_ssm_dtype")
        if key in text}
    if declared_linear and any(type(value) not in (int, str) for value in declared_linear.values()):
        raise ValueError("linear attention fields must be integers or strings")
    declared_indexer = {key: text[key] for key in (
        "indexer_budget", "indexer_compress_ratio", "indexer_head_dim", "indexer_kv_heads",
        "indexer_n_heads") if key in text}
    if any(type(value) is not int or value < 1 for value in declared_indexer.values()):
        raise ValueError("indexer fields must be positive integers")

    ple_raw = text.get("ple_layer_ids", config.get("ple_layer_ids"))
    ple_layers = _number_tuple(ple_raw, "ple_layer_ids")
    if any(type(item) is not int or item < 0 or (layers and item >= layers) for item in ple_layers):
        raise ValueError("ple_layer_ids must be layer indices inside num_hidden_layers")
    ple_dtype = text.get("ple_embedding_dtype", config.get("ple_embedding_dtype"))
    if ple_dtype is not None and ple_dtype not in ("nvfp4", "float8_e4m3fn"):
        raise ValueError("ple_embedding_dtype must be 'nvfp4', 'float8_e4m3fn' or absent")
    ngram_vocab = _optional_positive_int(text.get("ngram_vocab_size_base"), "ngram_vocab_size_base")
    ple_dim = _optional_positive_int(text.get("ple_embed_dim"), "ple_embed_dim")
    ple_elements = ngram_vocab * ple_dim if None not in (ngram_vocab, ple_dim) else None

    quantization = None
    quant = config.get("quantization_config") or text.get("quantization_config")
    if isinstance(quant, dict) and isinstance(quant.get("quant_method"), str):
        quantization = quant["quant_method"]

    profile = ModelProfile(
        name=name or (config.get("architectures") or [""])[0] or str(text.get("model_type") or ""),
        repo_id=repo_id,
        architectures=_string_tuple(config.get("architectures"), "architectures"),
        model_type=str(config.get("model_type") or ""),
        text_model_type=str(text.get("model_type") or ""),
        hidden_size=hidden, num_hidden_layers=layers, layer_types=layer_types,
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
        max_position_embeddings=_positive_int(text.get("max_position_embeddings"), "max_position_embeddings"),
        vocab_size=_positive_int(text.get("vocab_size"), "vocab_size"),
        moe=moe, num_experts=num_experts, experts_per_token=experts_per_token,
        moe_intermediate_size=moe_intermediate, shared_expert_intermediate_size=shared_expert,
        mtp_layers=mtp_layers or 0, mtp_hybrid=mtp_hybrid,
        vision=vision, vision_layers=vision_layers, vision_hidden_size=vision_hidden,
        partial_rotary_factor=_optional_number(rope.get("partial_rotary_factor",
                                                        text.get("partial_rotary_factor")),
                                               "partial_rotary_factor"),
        rope_theta=_optional_number(rope.get("rope_theta", text.get("rope_theta")), "rope_theta"),
        mrope_sections=mrope_sections,
        linear_attention=declared_linear or None,
        sparse_indexer=declared_indexer or None,
        ple_layers=ple_layers, ple_embedding_dtype=ple_dtype,
        ple_table_elements=ple_elements,
        quantization=quantization, engine=engine, declaration=declaration,
        facts_source=facts_source,
    )
    return profile


# Declared text_config fields of https://huggingface.co/Qwen/Qwen4-35B-A3B
# config.json (sha256 14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba).
_QWEN4_35B_A3B_LAYER_TYPES = (
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
    'linear_attention', 'linear_attention', 'linear_attention', 'full_attention',
)

_QWEN4_35B_A3B_TEXT = {
    'attention_bias': False,
    'bos_token_id': 248044,
    'eos_token_id': 248044,
    'full_attention_interval': 4,
    'head_dim': 256,
    'hidden_act': 'silu',
    'hidden_size': 2048,
    'indexer_budget': 2048,
    'indexer_compress_ratio': 4,
    'indexer_head_dim': 128,
    'indexer_kv_heads': 1,
    'indexer_n_heads': 4,
    'layer_types': _QWEN4_35B_A3B_LAYER_TYPES,
    'linear_conv_kernel_dim': 4,
    'linear_key_head_dim': 128,
    'linear_num_key_heads': 16,
    'linear_num_value_heads': 32,
    'linear_value_head_dim': 128,
    'mamba_ssm_dtype': 'float32',
    'max_position_embeddings': 1048576,
    'moe_intermediate_size': 512,
    'ple_embed_dim': 2048,
    'ple_layer_ids': [2],
    'model_type': 'qwen4_moe_text',
    'mtp': {'hybrid': True, 'layer_types': ['full_attention'],
            'num_hidden_layers': 1, 'rope_theta': 10000000},
    'mtp_num_hidden_layers': 1,
    'ngram_vocab_size_base': 10_000_000,
    'num_attention_heads': 16,
    'num_experts': 256,
    'num_experts_per_tok': 8,
    'num_hidden_layers': 40,
    'num_key_value_heads': 2,
    'partial_rotary_factor': 0.25,
    'rope_parameters': {'mrope_interleaved': True, 'mrope_section': [11, 11, 10],
                        'partial_rotary_factor': 0.25, 'rope_theta': 10000000,
                        'rope_type': 'default'},
    'rope_theta': 10000000,
    'shared_expert_intermediate_size': 512,
    'tie_word_embeddings': False,
    'vocab_size': 248320,
}

_QWEN4_RECIPE = "https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B"
_QWEN4_ENGINE = EngineDefaults(
    trust_remote_code=True,
    enable_prefix_caching=True,
    max_model_len_auto=True,
    kv_cache_dtype='nvfp4',
    indexer_kv_dtype='fp8',
    disable_flashinfer_autotune=True,
    tool_call_parser='qwen4',
    reasoning_parser='qwen4',
    speculative={'method': 'mtp', 'num_speculative_tokens': 3,
                 'index_share_for_mtp_iteration': True},
    environment={'VLLM_USE_RUST_FRONTEND': '1'},
    gpu_weight_bytes=39_700_000_000,
    host_ngram_bytes=20_500_000_000,
    required_engine_commit='937ab3837e9b19af5e79681c800e3c2edd3920e5',
    required_engine_image='vllm/vllm-openai:qwen4',
    engine_state='upstream_main_only_not_in_released_tags',
    source=_QWEN4_RECIPE,
)

QWEN4_35B_A3B = from_model_config(
    {'architectures': ['Qwen4MoeForConditionalGeneration'], 'model_type': 'qwen4_moe',
     'text_config': _QWEN4_35B_A3B_TEXT,
     'vision_config': {'depth': 27, 'hidden_size': 1152, 'model_type': 'qwen4_moe_vision'}},
    name='Qwen4-35B-A3B', repo_id='Qwen/Qwen4-35B-A3B', engine=_QWEN4_ENGINE,
    facts_source='https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json '
                 '(sha256 14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba)',
)

TARGET_MODEL = QWEN4_35B_A3B

QWEN4_FAMILIES = ('qwen4_moe', 'qwen4_moe_text')

REGISTRY = {}
for _profile in (QWEN4_35B_A3B,):
    for _key in (_profile.model_type, _profile.text_model_type):
        if _key:
            REGISTRY[_key] = _profile

# Official variants (pre-quantized or mirrored) declare the same architecture;
# they resolve to the target profile before any weights exist, which keeps
# ``oryn profile`` and download preflight usable for the FP8 release too.
QWEN4_VARIANT_REPOS = ('Qwen/Qwen4-35B-A3B-FP8',)
REPO_REGISTRY = {QWEN4_35B_A3B.repo_id: QWEN4_35B_A3B,
                 **{repo: QWEN4_35B_A3B for repo in QWEN4_VARIANT_REPOS}}
_VARIANT_SUFFIXES = ('-FP8', '-fp8', '-AWQ', '-awq', '-GPTQ', '-gptq',
                     '-NVFP4', '-nvfp4', '-INT4', '-int4', '-W4A16', '-w4a16')


def for_model_type(model_type):
    return REGISTRY.get(model_type)


def for_repo_id(repo_id):
    """Declared target lookup by repository id, before weights are downloaded."""
    if not isinstance(repo_id, str) or not repo_id:
        return None
    known = REPO_REGISTRY.get(repo_id)
    if known is not None:
        return known
    for suffix in _VARIANT_SUFFIXES:
        if repo_id.endswith(suffix):
            return REPO_REGISTRY.get(repo_id[:-len(suffix)])
    return None


def is_qwen4(model_type):
    return model_type in QWEN4_FAMILIES


def resolve(report):
    """Best profile for an inspected model report; ``None`` when none applies."""
    if not isinstance(report, dict):
        return None
    text = report.get('text_config')
    if not isinstance(text, dict):
        return None
    model_type = report.get('model_type') or text.get('model_type')
    known = for_model_type(model_type)
    try:
        declared = from_model_config({**report, 'text_config': text})
    except (ValueError, KeyError, TypeError):
        return known
    if known is not None:
        # Keep the upstream serving defaults, but never let the constant
        # override facts the user's checkpoint actually declares.
        declared.name, declared.repo_id = known.name, known.repo_id
        declared.engine = known.engine
        declared.facts_source = known.facts_source
    return declared


def _engine_bases(root):
    """Candidate package roots: the given root, plus ``<root>/vllm`` when nested."""
    path = Path(root)
    return [path, path / 'vllm'] if (path / 'vllm').is_dir() else [path]


def _read_text(path):
    try:
        return path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return ''


def engine_support(profile, root):
    """Whether an installed engine checkout provides the profile's required support.

    Pure filesystem probe of an engine root (no import); returns ``None`` for
    profiles without a declared engine requirement.  A missing marker means the
    requirement is *not* satisfied — never the opposite.

    Qwen4 needs three things that landed at different upstream commits: the
    experimental ``vllm/models/qwen4_exp`` package, the ``Qwen4MoeForConditionalGeneration``
    alias plus ``qwen4_moe`` config adapter for the released checkpoint's
    ``model_type``, and the ``qwen4`` tool/reasoning parser registrations.  A
    checkout carrying only the experimental package (e.g. vLLM ``ecd1e125``)
    cannot load the released checkpoint, so the package directory alone must
    never count as support.
    """
    if profile is None or profile.engine is None or not profile.engine.required_engine_commit:
        return None
    path = Path(root)
    base = {'checked_root': str(path),
            'required_commit': profile.engine.required_engine_commit,
            'required_image': profile.engine.required_engine_image,
            'engine_state': profile.engine.engine_state}
    if not path.is_dir():
        return {**base, 'provides_support': False, 'reason': 'engine_root_missing', 'checks': {}, 'missing': []}
    bases = _engine_bases(path)
    registry = next((candidate for candidate in
                     (base_dir / 'model_executor' / 'models' / 'registry.py' for base_dir in bases)
                     if candidate.is_file()), None)
    tool_registry = next((candidate for candidate in
                          (base_dir / 'tool_parsers' / '__init__.py' for base_dir in bases)
                          if candidate.is_file()), None)
    reasoning_registry = next((candidate for candidate in
                               (base_dir / 'reasoning' / '__init__.py' for base_dir in bases)
                               if candidate.is_file()), None)
    config_adapter = next((candidate for candidate in
                           (base_dir / 'transformers_utils' / 'config.py' for base_dir in bases)
                           if candidate.is_file()), None)
    model_dir = next((candidate for candidate in (base_dir / 'models' / 'qwen4_exp' for base_dir in bases)
                      if candidate.is_dir()), None)
    registry_text = _read_text(registry) if registry is not None else ''
    tool_text = _read_text(tool_registry) if tool_registry is not None else ''
    reasoning_text = _read_text(reasoning_registry) if reasoning_registry is not None else ''
    config_text = _read_text(config_adapter) if config_adapter is not None else ''
    checks = {
        'registry': registry is not None,
        'qwen4_exp_module': 'vllm.models.qwen4_exp' in registry_text,
        'qwen4_moe_alias': 'Qwen4MoeForConditionalGeneration' in registry_text,
        'qwen4_moe_config_adapter': 'qwen4_moe' in config_text,
        'qwen4_exp_package': model_dir is not None,
        'mtp_class': 'Qwen4ExpMTP' in registry_text,
        'tool_call_parser': '"qwen4"' in tool_text,
        'reasoning_parser': '"qwen4"' in reasoning_text,
    }
    missing = [name for name, present in checks.items() if not present]
    exposes = checks['qwen4_exp_module'] and checks['qwen4_exp_package'] and checks['qwen4_moe_alias']
    if not checks['registry']:
        reason = 'engine_registry_missing'
    elif not checks['qwen4_exp_module'] or not checks['qwen4_exp_package']:
        reason = 'qwen4_model_missing'
    elif not checks['qwen4_moe_alias']:
        reason = 'qwen4_moe_alias_missing'
    else:
        reason = 'supported'
    markers = [candidate for candidate in (registry, tool_registry, reasoning_registry, config_adapter, model_dir)
               if candidate is not None]
    return {**base, 'provides_support': bool(exposes), 'reason': reason, 'checks': checks, 'missing': missing,
            'checked_markers': [str(marker.relative_to(path)) if marker.is_relative_to(path) else str(marker)
                                for marker in markers]}


def describe(profile, kv_element_bytes=2):
    """JSON-safe profile summary for CLI/evidence output."""
    if profile is None:
        return {'profile': None, 'reason': 'no_declared_profile_for_checkpoint'}
    result = profile.as_dict()
    result.pop('engine', None)
    try:
        result['kv_geometry'] = profile.kv_geometry(kv_element_bytes)
    except ValueError as exc:
        result['kv_geometry'] = {'error': str(exc)}
    result['linear_state'] = profile.linear_state_estimate()
    result['ngram_host'] = profile.ngram_host_bytes()
    result['engine_defaults'] = profile.engine.as_dict() if profile.engine is not None else None
    return result

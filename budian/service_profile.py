"""Startup-only settings summary. No prompt text, credentials or request data."""
import importlib.metadata
import importlib.util
from pathlib import Path

from . import model_profile
from .backends import selected
from .config import CONTEXT_LIMIT
from .hardware import profile_kv_geometry
from .model import json_object
from .modes import resource_policy
from .protocol import resolve_protocol, template_info


def _installed_vllm_version():
    try:
        return importlib.metadata.version('vllm')
    except importlib.metadata.PackageNotFoundError:
        return None


def _vllm_engine_root():
    """Locate an installed vLLM source tree without importing or running it."""
    try:
        distribution = importlib.metadata.distribution('vllm')
    except importlib.metadata.PackageNotFoundError:
        distribution = None
    if distribution is not None:
        located = Path(distribution.locate_file('vllm'))
        if located.is_dir():
            return located
    try:
        spec = importlib.util.find_spec('vllm')
    except (ImportError, ValueError, AttributeError):
        spec = None
    for location in getattr(spec, 'submodule_search_locations', None) or ():
        path = Path(location)
        if path.is_dir():
            return path
    return None


def _engine_ready(profile):
    """Declared engine requirement vs the installed engine; never optimistic."""
    engine = profile.engine if profile is not None else None
    if engine is None or not engine.required_engine_commit:
        return None
    root = _vllm_engine_root()
    version = _installed_vllm_version()
    if root is None:
        return {'provides_support': False, 'installed': False, 'reason': 'vllm_not_installed',
                'installed_version': version,
                'required_commit': engine.required_engine_commit,
                'required_image': engine.required_engine_image,
                'engine_state': engine.engine_state}
    support = model_profile.engine_support(profile, root) or {}
    support['installed'] = True
    support['installed_version'] = version
    return support


def _model_profile_section(profile):
    return {'name': profile.name, 'repo_id': profile.repo_id,
            'model_type': profile.model_type, 'text_model_type': profile.text_model_type,
            'hybrid': profile.hybrid,
            'full_attention_layers': profile.full_attention_layers,
            'linear_attention_layers': profile.linear_attention_layers,
            'native_context': profile.native_context,
            'moe': profile.moe, 'num_experts': profile.num_experts,
            'experts_per_token': profile.experts_per_token,
            'mtp_layers': profile.mtp_layers,
            'vision': profile.vision, 'vision_layers': profile.vision_layers,
            'declaration': profile.declaration, 'quantization': profile.quantization,
            'facts_source': profile.facts_source}


def profile(config):
    root = Path(config.repository.path)
    model = {}
    if config.repository.path and (root / 'config.json').is_file():
        path = root / 'config.json'
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError('model config exceeds 8 MiB')
        model = json_object(path.read_text(encoding='utf-8'))
    text = model.get('text_config', model)
    if not isinstance(text, dict):
        raise ValueError('text_config must be an object')
    quantization = model.get('quantization_config') or text.get('quantization_config') or {}
    if not isinstance(quantization, dict):
        raise ValueError('quantization_config must be an object')
    template = template_info(config)
    protocol = resolve_protocol(config)
    tokenizer_present = any((root / filename).is_file() for filename in
                            ('tokenizer.json', 'tokenizer.model', 'spiece.model', 'vocab.json', 'vocab.txt'))
    warnings = []
    if not tokenizer_present:
        warnings.append('local_tokenizer_files_not_found')
    if not template['text']:
        warnings.append('chat_template_missing_or_named_variants')
    if config.enable_auto_tool_choice and not protocol['enable_auto_tool_choice']:
        warnings.append('automatic_tool_parser_not_identified')
    resolved = model_profile.resolve(model)
    engine_ready = _engine_ready(resolved)
    if engine_ready is not None and not engine_ready.get('provides_support'):
        warnings.append('engine_does_not_provide_qwen4_support_use_vllm_qwen4_image')
        if engine_ready.get('reason'):
            warnings.append('engine_support_reason_' + str(engine_ready['reason']))
    derived_profile = kv_geometry = engine_defaults = None
    if resolved is not None:
        derived_profile = _model_profile_section(resolved)
        engine_defaults = resolved.engine.as_dict() if resolved.engine is not None else None
        try:
            kv_geometry = profile_kv_geometry(resolved, config)
        except (ValueError, TypeError):
            warnings.append('kv_geometry_unavailable')
    return {'model': config.served_model_name, 'backend': selected(config),
            'model_type': model.get('model_type'), 'quantization': quantization.get('quant_method'),
            'model_profile': derived_profile, 'kv_geometry': kv_geometry,
            'engine_defaults': engine_defaults, 'engine_ready': engine_ready,
            'tokenizer_files_present': tokenizer_present, 'template_source': template['source'],
            'protocol': protocol, 'system_prompt_enabled': config.system_prompt_enabled and config.model_identity == 'oryn',
            'system_prompt_source': 'server_config' if config.system_prompt_enabled and config.model_identity == 'oryn' else 'client_only',
            'sampling': {'temperature': config.temperature, 'top_p': config.top_p,
                         'default_output_tokens': config.max_output_tokens,
                         'source': 'server_defaults_client_overridable'},
            'context': {'target_tokens': config.max_model_len, 'policy_ceiling_tokens': CONTEXT_LIMIT,
                        'auto_fit': config.auto_fit_context},
            'kv_dtype': config.kv_cache_dtype, 'vision_enabled': config.vision_enabled,
            'resources': resource_policy(config), 'warnings': warnings,
            'scope': 'startup_configuration_backend_loading_and_generation_are_separate_checks'}

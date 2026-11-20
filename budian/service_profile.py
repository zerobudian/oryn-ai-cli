"""Startup-only settings summary. No prompt text, credentials or request data."""
from pathlib import Path

from .backends import selected
from .config import CONTEXT_LIMIT
from .model import json_object
from .modes import resource_policy
from .protocol import resolve_protocol, template_info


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
    return {'model': config.served_model_name, 'backend': selected(config),
            'model_type': model.get('model_type'), 'quantization': quantization.get('quant_method'),
            'tokenizer_files_present': tokenizer_present, 'template_source': template['source'],
            'protocol': protocol, 'system_prompt_enabled': config.system_prompt_enabled,
            'system_prompt_source': 'server_config' if config.system_prompt_enabled else 'client_only',
            'sampling': {'temperature': config.temperature, 'top_p': config.top_p,
                         'default_output_tokens': config.max_output_tokens,
                         'source': 'server_defaults_client_overridable'},
            'context': {'target_tokens': config.max_model_len, 'policy_ceiling_tokens': CONTEXT_LIMIT,
                        'auto_fit': config.auto_fit_context},
            'kv_dtype': config.kv_cache_dtype, 'vision_enabled': config.vision_enabled,
            'resources': resource_policy(config), 'warnings': warnings,
            'scope': 'startup_configuration_backend_loading_and_generation_are_separate_checks'}

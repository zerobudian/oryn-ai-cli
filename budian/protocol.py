"""Select parsers from the actual local template, with explicit overrides."""
from pathlib import Path
from .model import json_object


def template_info(config):
    if not config.repository.path:
        return {'source': 'missing', 'text': ''}
    root = Path(config.repository.path)
    path = root / 'chat_template.jinja'
    if path.is_file():
        if path.stat().st_size > 1024 * 1024:
            raise ValueError('chat template exceeds 1 MiB')
        return {'source': 'chat_template.jinja', 'text': path.read_text(encoding='utf-8')}
    path = root / 'tokenizer_config.json'
    if path.is_file():
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError('tokenizer config exceeds 8 MiB')
        value = json_object(path.read_text(encoding='utf-8')).get('chat_template', '')
        if isinstance(value, str):
            return {'source': 'tokenizer_config.json', 'text': value}
        # Named templates can change with the request's tools. Leave parser
        # selection explicit until all variants have a verified common format.
        return {'source': 'named_templates_require_explicit_parser', 'text': ''}
    return {'source': 'missing', 'text': ''}


def _declared_profile(config):
    """Declared profile from local config.json, else the named target repo."""
    from . import model_profile
    path = config.repository.path
    if path:
        file = Path(path) / 'config.json'
        try:
            if file.is_file():
                root = json_object(file.read_text(encoding='utf-8'))
                text = root.get('text_config')
                report = root if isinstance(text, dict) else {**root, 'text_config': root}
                profile = model_profile.resolve(report)
                if profile is not None:
                    return profile
        except (OSError, ValueError, TypeError):
            pass
    return model_profile.for_repo_id(config.repository.repo_id)


def _overall_source(sources):
    values = [value for value in sources.values() if value]
    if not values:
        return None
    return values[0] if all(value == values[0] for value in values) else 'mixed'


def resolve_protocol(config):
    info = template_info(config)
    text = info['text']
    from . import model_profile
    profile = _declared_profile(config)
    # Qwen4 checkpoints declare model_type qwen4_moe / qwen4_moe_text; the
    # parsed protocol is the XML Qwen3-Coder format, but vLLM's parser name is
    # ``qwen4`` for both tools and reasoning (no qwen4_coder exists).
    qwen4 = profile is not None and model_profile.is_qwen4(profile.model_type)
    template_missing = (info['source'] in ('missing', 'named_templates_require_explicit_parser')
                        or not text)
    warnings = []
    sources = {}

    configured = config.tool_call_parser
    if configured is None:
        tool = None
        sources['tool_call'] = None
    elif configured != "auto":
        tool = configured
        sources['tool_call'] = 'explicit'
    elif qwen4 and "<tool_call>" in text and "<function=" in text:
        tool = "qwen4"
        sources['tool_call'] = 'template_markers'
    elif qwen4 and template_missing:
        tool = "qwen4"
        sources['tool_call'] = 'model_profile_default'
        warnings.append('tool_parser_from_model_profile_default_without_template')
    elif qwen4:
        # A present template without Qwen4 markers is not the Qwen4 protocol;
        # never fall back to qwen3_coder/hermes just because the profile says
        # qwen4.  An explicit parser override remains the only way to choose.
        tool = None
        sources['tool_call'] = None
    else:
        tool = "qwen3_coder" if "<tool_call>" in text and "<function=" in text else ("hermes" if "<tool_call>" in text and '"arguments"' in text else None)
        sources['tool_call'] = 'template_markers' if tool else None

    configured = config.reasoning_parser
    if configured is None:
        reasoning = None
        sources['reasoning'] = None
    elif configured != "auto":
        reasoning = configured
        sources['reasoning'] = 'explicit'
    elif qwen4 and "<think" in text and "</think" in text:
        # Qwen4 renders ``<think …</think`` (no angle bracket before the
        # payload), unlike the Qwen3 ``thinking`` markers.
        reasoning = "qwen4"
        sources['reasoning'] = 'template_markers'
    elif qwen4 and template_missing:
        reasoning = "qwen4"
        sources['reasoning'] = 'model_profile_default'
        warnings.append('reasoning_parser_from_model_profile_default_without_template')
    elif qwen4:
        reasoning = None
        sources['reasoning'] = None
    else:
        # qwen3 parser understands the think markers; require the complete pair.
        reasoning = "qwen3" if "<think>" in text and "</think>" in text else None
        sources['reasoning'] = 'template_markers' if reasoning else None

    return {"tool_call_parser": tool, "reasoning_parser": reasoning,
            "enable_auto_tool_choice": bool(config.enable_auto_tool_choice and tool),
            "parser_source": _overall_source(sources),
            "parser_sources": sources,
            "warnings": warnings,
            "note": "auto inspects the local template; custom output formats require explicit parser configuration"}

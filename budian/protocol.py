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


def resolve_protocol(config):
    text = template_info(config)['text']
    tool = config.tool_call_parser
    if tool == "auto":
        tool = "qwen3_coder" if "<tool_call>" in text and "<function=" in text else ("hermes" if "<tool_call>" in text and '"arguments"' in text else None)
    reasoning = config.reasoning_parser
    if reasoning == "auto":
        # qwen3 parser understands the think markers; require the complete pair.
        reasoning = "qwen3" if "<think>" in text and "</think>" in text else None
    return {"tool_call_parser": tool, "reasoning_parser": reasoning,
            "enable_auto_tool_choice": bool(config.enable_auto_tool_choice and tool),
            "note": "auto inspects the local template; custom output formats require explicit parser configuration"}

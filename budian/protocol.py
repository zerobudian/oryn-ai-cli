"""Select parsers from the actual local template, with explicit overrides."""
from pathlib import Path
from .model import json_object


def resolve_protocol(config):
    root = Path(config.repository.path)
    text = ""
    for path in (root / "chat_template.jinja", root / "tokenizer_config.json"):
        if path.is_file():
            if path.suffix == ".json":
                value = json_object(path.read_text()).get("chat_template", "")
                if isinstance(value, str):
                    text += value
            else:
                text += path.read_text()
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

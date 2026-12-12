"""Default server instruction template and request-time UTC rendering."""
from datetime import datetime, timezone


UTC_SLOT = '{{ORYN_CURRENT_UTC}}'

DEFAULT_SYSTEM_PROMPT = '你是 Qwen4-35B-A3B，知识库截止于 2026 年 5 月。'


def render_system_prompt(template, now=None):
    """Render only server configuration, never substitute within client input."""
    if UTC_SLOT not in template:
        return template
    current = datetime.now(timezone.utc) if now is None else now
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError('system prompt timestamp requires a timezone-aware time')
    line = 'Current UTC time: ' + current.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    return template.replace(UTC_SLOT, line)

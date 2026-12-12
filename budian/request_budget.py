"""Backend token counting where exact rendering is cheap; bounded estimates elsewhere."""
import asyncio
from dataclasses import dataclass
import json

import httpx
from .performance import usage_counts

from .backends import selected


@dataclass
class PromptBudget:
    count: int
    exact: bool
    context_limit: int
    source: str


def estimated_prompt(body, limit):
    # UTF-8 bytes plus framing is a work estimate, not a tokenizer guarantee.
    # Images reserve the entire context rather than tokenizing Base64 as text.
    payload = {key: body[key] for key in ('prompt', 'messages', 'tools') if key in body}
    for message in body.get('messages', []):
        content = message.get('content')
        if isinstance(content, list) and any(p.get('type') in ('image_url', 'video_url') for p in content):
            return PromptBudget(limit, False, limit, 'visual_budget_backend_checks_actual_tokens')
    size = len(json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode())
    return PromptBudget(min(limit, size + 64), False, limit, 'utf8_framing_estimate')


async def prompt_budget(body, config, client):
    estimate = estimated_prompt(body, config.max_model_len)
    if not config.adaptive_admission or selected(config) == 'mlx' or estimate.source.startswith('visual'):
        return estimate
    if config.admission_token_counting == 'estimate':
        return estimate
    if (config.admission_token_counting == 'auto' and not body.get('tools') and
            estimate.count < max(1, estimate.context_limit // 4)):
        return estimate
    # tool_choice can alter rendering without a corresponding tokenize field.
    # Leave final enforcement to generation rather than label a different render exact.
    if body.get('tool_choice') not in (None, 'auto'):
        return estimate
    count = await backend_token_count(body, client, config.admission_tokenize_timeout_seconds)
    if count is not None:
        tokens, maximum = count
        return PromptBudget(tokens, True, min(estimate.context_limit, maximum), 'backend_tokenize')
    return estimate


async def backend_token_count(body, client, timeout):
    payload = {key: body[key] for key in ('model', 'messages', 'prompt', 'tools') if key in body}
    try:
        async with asyncio.timeout(timeout):
            async with client.stream('POST', '/tokenize', json=payload) as response:
                if response.status_code != 200:
                    return None
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > 8 * 1024 * 1024:
                        return None
                result = json.loads(data)
        count, maximum = result.get('count'), result.get('max_model_len')
        if type(count) is int and count >= 0 and type(maximum) is int and maximum > 0:
            return count, maximum
    except (httpx.HTTPError, TimeoutError, ValueError, AttributeError, RecursionError):
        pass
    return None


class StreamTiming:
    """Observe the first actual generated content, never HTTP headers or role packets."""
    def __init__(self, sequences=1):
        self.pending = b''
        self.first_seen = False
        self.sequences = sequences
        self.finished_indices = set()
        self.error = False
        self.disabled = False
        self.dropping_line = False
        self.usage = None

    @property
    def terminal(self):
        return len(self.finished_indices) == self.sequences

    def feed(self, data):
        first = False
        if self.dropping_line:
            boundary = data.find(b'\n')
            if boundary < 0:
                return False
            data = data[boundary+1:]
            self.dropping_line = False
        self.pending += data
        while b'\n' in self.pending:
            line, self.pending = self.pending.split(b'\n', 1)
            if len(line) > 1024 * 1024:
                self.disabled = True
                continue
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                continue  # A sentinel without a finish/error packet is not success.
            try:
                item = json.loads(line[5:])
                observed_usage = usage_counts(item.get('usage'))
                if observed_usage is not None:
                    self.usage = observed_usage
                if item.get('error'):
                    self.error = True
                for choice in item.get('choices', []):
                    delta = choice.get('delta') or {}
                    if choice.get('finish_reason') is not None:
                        index = choice.get('index', 0)
                        if type(index) is int and 0 <= index < self.sequences:
                            self.finished_indices.add(index)
                    if (choice.get('text') or delta.get('content') or delta.get('reasoning_content')
                            or delta.get('tool_calls')) and not self.first_seen and not self.disabled:
                        self.first_seen, first = True, True
            except (ValueError, AttributeError, TypeError):
                continue
        if len(self.pending) > 1024 * 1024:
            self.pending, self.disabled, self.dropping_line = b'', True, True
        return first


class SSEGate:
    """Withhold backend DONE until relay validation; bound partial-line storage.

    Large content lines pass through incrementally; only a short pending line is
    retained. Framing, text and tool arguments are otherwise byte-preserved.
    """
    def __init__(self):
        self.pending = b''
        self.long_line = False
        self.saw_done = False

    def feed(self, data):
        if self.saw_done:
            return b''
        data = self.pending + data
        self.pending = b''
        pieces = data.split(b'\n')
        output = []
        for piece in pieces[:-1]:
            if not self.long_line and piece.startswith(b'data:') and piece[5:].strip() == b'[DONE]':
                self.saw_done = True
                return b''.join(output)
            output.append(piece+b'\n')
            self.long_line = False
        tail = pieces[-1]
        if self.long_line or len(tail) > 64 * 1024:
            output.append(tail)
            self.long_line = True
        else:
            self.pending = tail
        return b''.join(output)

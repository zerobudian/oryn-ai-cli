"""Bounded content-free request statistics; missing backend usage stays unknown."""
from collections import Counter, deque
import math
import statistics


def usage_counts(value):
    if not isinstance(value, dict):
        return None
    values = tuple(value.get(name) for name in ('prompt_tokens', 'completion_tokens'))
    if all(type(n) is int and 0 <= n <= 2**31 for n in values):
        return values
    return None


class PerformanceStats:
    def __init__(self, started, window=4096):
        self.started = started
        self.counts = Counter()
        self.input_tokens = self.output_tokens = 0
        self.ttfts = deque(maxlen=window)
        self.speeds = deque(maxlen=window)
        self.ttft_sum = 0.0
        self.ttft_count = 0
        self.fastest_ttft = None

    def record(self, outcome, duration, ttft=None, usage=None):
        self.counts[outcome] += 1
        if outcome != 'completed':
            return
        if ttft is not None and math.isfinite(ttft) and ttft >= 0:
            self.ttfts.append(ttft)
            self.ttft_count += 1
            self.ttft_sum += ttft
            self.fastest_ttft = ttft if self.fastest_ttft is None else min(ttft, self.fastest_ttft)
        if usage is None:
            self.counts['completed_without_usage'] += 1
            return
        self.input_tokens += usage[0]
        self.output_tokens += usage[1]
        if math.isfinite(duration) and duration > 0:
            self.speeds.append(usage[1] / duration)

    def snapshot(self, now):
        elapsed = max(0, now - self.started)
        return {'counts': dict(self.counts), 'input_tokens': self.input_tokens, 'output_tokens': self.output_tokens,
                'uptime_seconds': elapsed,
                'input_tokens_per_second': self.input_tokens / elapsed if elapsed else None,
                'output_tokens_per_second': self.output_tokens / elapsed if elapsed else None,
                'total_tokens_per_second': (self.input_tokens + self.output_tokens) / elapsed if elapsed else None,
                'ttft_p50_seconds': statistics.median(self.ttfts) if self.ttfts else None,
                'ttft_mean_seconds': self.ttft_sum / self.ttft_count if self.ttft_count else None,
                'fastest_ttft_seconds': self.fastest_ttft,
                'request_output_tokens_per_second_p50': statistics.median(self.speeds) if self.speeds else None,
                'quantile_window_limit': self.ttfts.maxlen, 'ttft_sample_count': self.ttft_count,
                'usage_sample_count': self.counts['completed'] - self.counts['completed_without_usage'],
                'scope': 'current gateway instance; successful requests with backend usage only; TTFT observed on streaming content; rates include queue/transport and idle time, not GPU kernel timings'}


def append_snapshot(directory, snapshot, maximum_bytes=10 * 1024 * 1024, *, name='performance.jsonl'):
    """Append an internally generated aggregate; two bounded private files, no payloads."""
    import json
    import os
    from pathlib import Path
    import stat
    encoded = (json.dumps(snapshot, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if len(encoded) > maximum_bytes:
        raise ValueError('performance snapshot exceeds log size limit')
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if name not in {'performance.jsonl', 'resource-performance.jsonl'}:
        raise ValueError('invalid performance log name')
    path = root / name
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('performance log must be a regular file')
        if os.fstat(fd).st_size + len(encoded) > maximum_bytes:
            os.replace(path, root / (name + '.1'))
            os.close(fd)
            fd = None
            fd = os.open(path, flags, 0o600)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError('performance log must be a regular file')
        os.fchmod(fd, 0o600)
        offset = 0
        while offset < len(encoded):
            written = os.write(fd, encoded[offset:])
            if written <= 0:
                raise OSError('performance log write made no progress')
            offset += written
    finally:
        if fd is not None:
            os.close(fd)


class RequestCounter:
    """Count generation HTTP arrivals, including authentication/ingress rejection."""
    def __init__(self, app, stats):
        self.app, self.stats = app, stats

    async def __call__(self, scope, receive, send):
        if (scope['type'] == 'http' and scope.get('method') == 'POST' and
                scope.get('path') in {'/v1/chat/completions', '/v1/completions', '/v1/responses'}):
            self.stats.counts['received_requests'] += 1
        await self.app(scope, receive, send)

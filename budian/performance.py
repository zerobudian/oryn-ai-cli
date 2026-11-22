"""Bounded content-free request statistics; missing backend usage stays unknown."""
from collections import Counter, deque
import math
import re
import statistics
from .metric_labels import engine_index


def engine_token_counters(text):
    """Accept exactly one valid upstream series for each token counter.

    Multiple series cannot safely be collapsed without tracking their identities
    and reset events, so leave throughput unavailable rather than miscount.
    """
    names = {'prompt_tokens_total', 'generation_tokens_total'}
    found = {}
    for line in text.splitlines():
        match = re.match(r'^vllm:(prompt_tokens_total|generation_tokens_total)(\{[^}\n]*\})?\s+(\S+)(?:\s|$)', line)
        if not match:
            continue
        name = match[1]
        if name in found:
            return None
        try:
            value = float(match[3])
        except ValueError:
            return None
        # Float counters beyond this lose unit precision.
        if not math.isfinite(value) or not 0 <= value <= 2**53:
            return None
        # Labels are used only transiently to ensure the two series correspond
        # to the same engine; they are never stored in statistics or logs.
        found[name] = (match[2] or '', value)
    if set(found) != names:
        return None
    if found['prompt_tokens_total'][0] != found['generation_tokens_total'][0]:
        return None
    index = engine_index(found['prompt_tokens_total'][0])
    if index is None:
        return None
    return found['prompt_tokens_total'][1], found['generation_tokens_total'][1], index


def spec_decode_counters(text):
    """Accept exactly one valid draft/accept counter series for one engine."""
    names = {'spec_decode_num_draft_tokens_total', 'spec_decode_num_accepted_tokens_total'}
    found = {}
    for line in text.splitlines():
        match = re.match(r'^vllm:(spec_decode_num_draft_tokens_total|spec_decode_num_accepted_tokens_total)'
                         r'(\{[^}\n]*\})?\s+(\S+)(?:\s|$)', line)
        if not match:
            continue
        name = match[1]
        if name in found:
            return None
        try:
            value = float(match[3])
        except ValueError:
            return None
        if not math.isfinite(value) or not 0 <= value <= 2**53:
            return None
        found[name] = (match[2] or '', value)
    if set(found) != names:
        return None
    if found['spec_decode_num_draft_tokens_total'][0] != found['spec_decode_num_accepted_tokens_total'][0]:
        return None
    index = engine_index(found['spec_decode_num_draft_tokens_total'][0])
    if index is None:
        return None
    return found['spec_decode_num_draft_tokens_total'][1], found['spec_decode_num_accepted_tokens_total'][1], index


class NativeThroughput:
    """Peak observed window means from upstream counters; no per-request data."""
    def __init__(self, maximum_gap=30, stale_after=15):
        self.maximum_gap, self.stale_after = maximum_gap, stale_after
        self.previous = None
        self.latest = None
        self.peak = None
        self.samples = 0
        self.reason = 'awaiting_counters'

    def observe(self, text, now):
        counters = engine_token_counters(text)
        if counters is None:
            self.previous, self.latest = None, None
            self.reason = 'missing_or_ambiguous_counters'
            return
        previous, self.previous = self.previous, (now, counters)
        if previous is None or previous[1][2] != counters[2]:
            self.latest = None
            self.reason = 'baseline'
            return
        elapsed = now - previous[0]
        if not math.isfinite(elapsed) or elapsed <= 0 or elapsed > self.maximum_gap:
            self.latest = None
            self.reason = 'invalid_or_stale_interval'
            return
        if any(current < old for current, old in zip(counters[:2], previous[1][:2], strict=True)):
            self.latest = None
            self.reason = 'counter_reset'
            return
        prompt, generation = ((current - old) / elapsed for current, old in zip(counters[:2], previous[1][:2], strict=True))
        total = prompt + generation
        if not all(math.isfinite(value) for value in (prompt, generation, total)):
            self.latest = None
            self.reason = 'invalid_rate'
            return
        self.latest = {'prompt_tokens_per_second': prompt, 'generation_tokens_per_second': generation,
                       'total_tokens_per_second': total, 'window_seconds': elapsed, 'sampled_at': now}
        if self.peak is None or total > self.peak['total_tokens_per_second']:
            self.peak = dict(self.latest)
        self.samples += 1
        self.reason = 'sampled'

    def unavailable(self):
        self.previous, self.latest = None, None
        self.reason = 'metrics_unavailable'

    def snapshot(self, now):
        current = self.latest
        stale = current is not None and now - current['sampled_at'] > self.stale_after
        def public(value):
            return {key: val for key, val in value.items() if key != 'sampled_at'} if value else None
        return {'current': None if stale else public(current), 'peak': public(self.peak), 'windows': self.samples,
                'status': 'stale' if stale else self.reason,
                'scope': 'single upstream engine; observed counter deltas per sampling window; upstream prompt total includes cached input and may be credited at prefill completion; not instantaneous or GPU-kernel throughput'}


class MTPAcceptance:
    """Speculative draft/acceptance counters; window ratio plus cumulative totals."""
    def __init__(self, maximum_gap=30, stale_after=15):
        self.maximum_gap, self.stale_after = maximum_gap, stale_after
        self.previous = None
        self.totals = None
        self.latest = None
        self.peak = None
        self.samples = 0
        self.reason = 'awaiting_counters'

    def observe(self, text, now):
        counters = spec_decode_counters(text)
        if counters is None:
            self.previous, self.latest, self.totals = None, None, None
            self.reason = 'missing_or_ambiguous_counters'
            return
        if counters[1] > counters[0]:
            self.previous, self.latest, self.totals = None, None, None
            self.reason = 'invalid_counters'
            return
        previous, self.previous = self.previous, (now, counters)
        self.totals = {'draft_tokens': counters[0], 'accepted_tokens': counters[1]}
        if previous is None or previous[1][2] != counters[2]:
            self.latest = None
            self.reason = 'baseline'
            return
        elapsed = now - previous[0]
        if not math.isfinite(elapsed) or elapsed <= 0 or elapsed > self.maximum_gap:
            self.latest = None
            self.reason = 'invalid_or_stale_interval'
            return
        if any(current < old for current, old in zip(counters[:2], previous[1][:2], strict=True)):
            self.latest = None
            self.reason = 'counter_reset'
            return
        draft = counters[0] - previous[1][0]
        accepted = counters[1] - previous[1][1]
        if draft <= 0:
            self.latest = None
            self.reason = 'no_drafts_in_window'
            return
        ratio = accepted / draft
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            self.latest = None
            self.reason = 'invalid_rate'
            return
        self.latest = {'acceptance_ratio': ratio, 'draft_tokens': draft,
                       'accepted_tokens': accepted, 'window_seconds': elapsed, 'sampled_at': now}
        if self.peak is None or ratio > self.peak['acceptance_ratio']:
            self.peak = dict(self.latest)
        self.samples += 1
        self.reason = 'sampled'

    def unavailable(self):
        self.previous, self.latest, self.totals = None, None, None
        self.reason = 'metrics_unavailable'

    def snapshot(self, now):
        current = self.latest
        stale = current is not None and now - current['sampled_at'] > self.stale_after
        def public(value):
            return {key: val for key, val in value.items() if key != 'sampled_at'} if value else None
        cumulative = None
        if self.totals is not None:
            drafts = self.totals['draft_tokens']
            cumulative = {**self.totals,
                          'acceptance_ratio': self.totals['accepted_tokens'] / drafts if drafts else None}
        return {'current': None if stale else public(current), 'peak': public(self.peak),
                'cumulative': cumulative, 'windows': self.samples,
                'status': 'stale' if stale else self.reason,
                'scope': 'single upstream engine; spec-decode draft/accept counter deltas per sampling window; a ratio requires speculative decoding to be enabled and drafting to occur'}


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
        self.native_throughput = NativeThroughput()
        self.mtp_acceptance = MTPAcceptance()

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
                'native_engine_throughput': self.native_throughput.snapshot(now),
                'mtp_acceptance': self.mtp_acceptance.snapshot(now),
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
                scope.get('path') in {'/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages'}):
            self.stats.counts['received_requests'] += 1
        await self.app(scope, receive, send)

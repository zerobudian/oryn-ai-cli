"""Content-free, synchronous admission state; callers serialize mutations.

Token reservations bound logical work, not device bytes or allocator guarantees.
No request payload, identity, token sequence or per-session cache is stored here.
"""
from collections import Counter, deque
from dataclasses import dataclass
import math
import re
from .modes import admission_recovery, concurrency_ceiling, resource_policy
from .metric_labels import engine_index


class AdmissionError(Exception):
    def __init__(self, reason, retry_after=1):
        self.reason, self.retry_after = reason, retry_after


@dataclass
class Ticket:
    number: int
    sequences: int
    tokens: int
    prompt_tokens: int
    estimated: bool
    enqueued: float
    started: float | None = None


def metric_values(text):
    """Accept finite nonnegative native metrics; malformed samples are absent."""
    names = {'kv_cache_usage_perc', 'gpu_cache_usage_perc', 'num_requests_running',
             'num_requests_waiting', 'spec_decode_num_draft_tokens_total',
             'spec_decode_num_accepted_tokens_total'}
    speculative = {'spec_decode_num_draft_tokens_total', 'spec_decode_num_accepted_tokens_total'}
    values = {}
    series = {}
    ambiguous = False
    for line in text.splitlines():
        match = re.match(r'^vllm:(\w+)(\{[^}\n]*\})?\s+([^\s]+)(?:\s|$)', line)
        if not match or match[1] not in names:
            continue
        if match[1] in speculative:
            if match[1] in series:
                ambiguous = True
            series[match[1]] = match[2] or ''
        try:
            number = float(match[3])
        except ValueError:
            continue
        if (math.isfinite(number) and number >= 0 and (not match[1].endswith('usage_perc') or number <= 1)
                and (match[1] not in speculative or number <= 2**53)):
            values[match[1]] = max(values.get(match[1], 0), number)
    index = engine_index(next(iter(series.values()), ''))
    if (ambiguous or set(series) != speculative or not speculative <= values.keys() or
            len(set(series.values())) != 1 or index is None):
        for name in speculative:
            values.pop(name, None)
    else:
        values['_spec_engine'] = index
    return values


class Admission:
    def __init__(self, config, now):
        self.config = config
        self.hard_limit = concurrency_ceiling(config)
        self.hard_tokens = config.admission_token_budget or config.max_model_len * self.hard_limit
        self.limit, self.token_limit = self.hard_limit, self.hard_tokens
        self.waiting, self.running = [], {}
        self.counter = 0
        self.last_change = now
        self.metrics_at = None
        self.metrics_stale = False
        self.kv_usage = None
        self.pressured = False
        self.reason = 'static_until_telemetry'
        self.healthy_windows = 0
        self.samples = 0
        self.service_ewma = None
        self.ttft_ewma = None
        self.counts = Counter()
        self.events = deque(maxlen=128)
        self.last_spec = None
        self.last_spec_at = None
        self.last_spec_engine = None
        self.mtp = {'status': 'insufficient_data', 'runtime_hot_tuning': False}
        self.revision = 0
        self._choice_revision = -1
        self._choice_until = float('-inf')
        self._choice = None

    @property
    def active(self):
        return sum(t.sequences for t in self.running.values())

    @property
    def reserved_tokens(self):
        return sum(t.tokens for t in self.running.values())

    def event(self, now, reason):
        self.revision += 1
        self.reason = reason
        self.events.append({'at': now, 'reason': reason, 'limit': self.limit,
                            'token_limit': self.token_limit, 'active': self.active})

    def retry_after(self):
        duration = self.service_ewma if self.service_ewma is not None else 1
        return max(1, min(60, math.ceil(duration / max(1, self.active) * (1 + len(self.waiting)))))

    def refresh(self, now):
        if (self.last_spec_at is not None and
                now - self.last_spec_at > self.config.admission_metrics_stale_seconds):
            self.invalidate_mtp('stale')
        if (self.config.adaptive_admission and self.metrics_at is not None and
                now - self.metrics_at > self.config.admission_metrics_stale_seconds and not self.metrics_stale):
            # Stale data never restores a limit that was reduced under pressure.
            self.pressured = False
            self.metrics_stale = True
            self.healthy_windows = 0
            self.event(now, 'telemetry_stale_hold')

    def invalidate_mtp(self, reason='unavailable'):
        self.last_spec = self.last_spec_at = None
        self.last_spec_engine = None
        self.mtp = {'status': reason, 'runtime_hot_tuning': False}

    def observe_mtp(self, values, now):
        drafted, accepted = values.get('spec_decode_num_draft_tokens_total'), values.get('spec_decode_num_accepted_tokens_total')
        if (type(drafted) not in (int, float) or type(accepted) not in (int, float) or
                not 0 <= accepted <= drafted <= 2**53):
            self.invalidate_mtp()
            return
        index = values.get('_spec_engine')
        if (self.last_spec is None or index != self.last_spec_engine or
                now <= self.last_spec_at or
                now - self.last_spec_at > self.config.admission_metrics_stale_seconds):
            self.mtp = {'status': 'insufficient_data', 'runtime_hot_tuning': False}
        else:
            d, a = drafted - self.last_spec[0], accepted - self.last_spec[1]
            if d > 0 and 0 <= a <= d:
                self.mtp = {'status': 'acceptance_only_not_speedup', 'acceptance_ratio': a / d,
                            'runtime_hot_tuning': False,
                            'recommendation': 'measure_paired_draft_verify_cost_before_changing_mtp'}
            elif d == 0 and a == 0:
                self.mtp = {'status': 'no_new_drafts', 'runtime_hot_tuning': False}
            else:
                self.mtp = {'status': 'counter_reset_or_invalid', 'runtime_hot_tuning': False}
        self.last_spec, self.last_spec_at = (drafted, accepted), now
        self.last_spec_engine = index

    def observe(self, values, now, resource_pressure=False, *, metrics_available=True):
        if metrics_available:
            self.observe_mtp(values, now)
        if not self.config.adaptive_admission:
            return
        self.revision += 1
        usage = values.get('kv_cache_usage_perc', values.get('gpu_cache_usage_perc'))
        if usage is not None:
            self.metrics_at, self.kv_usage = now, usage
            self.metrics_stale = False
            if self.reason in {'static_until_telemetry', 'telemetry_stale_hold'}:
                self.reason = 'telemetry_current_hold'
        overloaded = (resource_pressure or usage is not None and usage >= self.config.admission_kv_high_watermark or
                      values.get('num_requests_waiting', 0) > self.hard_limit)
        self.pressured = bool(overloaded)
        if overloaded:
            self.healthy_windows = 0
            if now - self.last_change >= self.config.admission_cooldown_seconds:
                self.limit = max(1, self.limit // 2)
                self.token_limit = max(min(self.hard_tokens, self.config.max_model_len), self.token_limit // 2)
                self.last_change = now
                self.event(now, 'resource_pressure')
        elif usage is not None and usage <= self.config.admission_kv_low_watermark:
            self.healthy_windows += 1
            recovery = admission_recovery(self.config, self.hard_limit)
            if self.healthy_windows >= recovery['healthy_windows'] and now - self.last_change >= self.config.admission_cooldown_seconds:
                if self.ttft_ewma is None or self.ttft_ewma <= self.config.admission_target_ttft_seconds:
                    growth = (min(recovery['max_slots_per_step'], max(1, len(self.waiting)))
                              if self.workload() == 'throughput' else 1)
                    self.limit = min(self.hard_limit, self.limit + growth)
                    self.token_limit = min(self.hard_tokens, self.token_limit + self.config.max_model_len * growth)
                    self.event(now, 'sustained_headroom')
                    self.last_change = now
                self.healthy_windows = 0
        else:
            self.healthy_windows = 0
    def enqueue(self, sequences, tokens, prompt_tokens, estimated, now):
        self.refresh(now)
        if sequences > self.hard_limit or tokens > self.hard_tokens:
            self.counts['rejected_budget'] += 1
            raise AdmissionError('request_exceeds_admission_budget', self.retry_after())
        self.counter += 1
        ticket = Ticket(self.counter, sequences, tokens, prompt_tokens, estimated, now)
        # An immediately runnable request does not consume queue capacity.
        self.waiting.append(ticket)
        self.revision += 1
        if len(self.waiting) > self.config.admission_queue_size and not self.can_start(ticket, now):
            self.waiting.pop()
            self.revision += 1
            self.counts['rejected_queue_full'] += 1
            raise AdmissionError('admission_queue_full', self.retry_after())
        self.counts['submitted'] += 1
        return ticket

    def can_start(self, ticket, now):
        return self.choose(now) is ticket

    def choose(self, now):
        self.refresh(now)
        if self._choice_revision == self.revision and now < self._choice_until:
            return self._choice
        self._choice_revision = self.revision
        self._choice_until = float('inf')
        self._choice = None
        if not self.waiting:
            return None
        # Every request needs at least one sequence. A release or limit
        # change invalidates the cached choice, aging alone cannot free slots.
        active = self.active
        if active >= self.limit:
            return None
        # Enqueue appends in ticket order and removals preserve that order.
        oldest = self.waiting[0]
        reserved = self.reserved_tokens
        long_running = sum(t.prompt_tokens >= self.config.admission_long_prompt_tokens for t in self.running.values())
        def fits(item):
            solo = (not self.running and not self.pressured and self.metrics_at is not None and
                    now - self.metrics_at <= self.config.admission_metrics_stale_seconds and
                    self.kv_usage <= self.config.admission_kv_low_watermark)
            sequence_limit = max(self.limit, item.sequences) if solo else self.limit
            token_limit = max(self.token_limit, item.tokens) if solo else self.token_limit
            return (active + item.sequences <= sequence_limit and reserved + item.tokens <= token_limit
                    and (item.prompt_tokens < self.config.admission_long_prompt_tokens or
                         long_running < self.config.admission_long_concurrency))
        # Once aged, reserve the next available capacity for the oldest request.
        if now - oldest.enqueued >= self.config.admission_aging_seconds:
            self._choice = oldest if fits(oldest) else None
            return self._choice
        self._choice_until = oldest.enqueued + self.config.admission_aging_seconds
        eligible = [item for item in self.waiting if fits(item)]
        if not eligible:
            return None
        candidate = min(eligible, key=lambda t: (t.prompt_tokens / self.config.max_model_len -
                                               (now - t.enqueued) / self.config.admission_aging_seconds, t.number))
        # A valid n/long request can run alone without waiting for auto expansion.
        self._choice = candidate
        return candidate

    def start(self, ticket, now):
        if not self.can_start(ticket, now):
            return False
        self.waiting.remove(ticket)
        ticket.started = now
        self.running[ticket.number] = ticket
        self.revision += 1
        self.counts['admitted'] += 1
        self.counts['estimated_admissions' if ticket.estimated else 'exact_admissions'] += 1
        return True

    def cancel_wait(self, ticket, reason='cancelled_queue'):
        if ticket in self.waiting:
            self.waiting.remove(ticket)
            self.revision += 1
            self.counts[reason] += 1

    def finish(self, ticket, now, outcome='completed'):
        if self.running.pop(ticket.number, None) is None:
            return False
        self.revision += 1
        duration = max(0, now - ticket.started)
        # Fast failures/429s are not evidence that generation became faster.
        if outcome == 'completed':
            self.service_ewma = duration if self.service_ewma is None else .2 * duration + .8 * self.service_ewma
            self.samples += 1
        self.counts[outcome] += 1
        return True

    def first_token(self, seconds, now):
        if not math.isfinite(seconds) or seconds < 0:
            return
        self.ttft_ewma = seconds if self.ttft_ewma is None else .2 * seconds + .8 * self.ttft_ewma
        if (self.config.adaptive_admission and self.samples >= 3 and self.workload() == 'throughput' and
                self.ttft_ewma > self.config.admission_target_ttft_seconds and
                now - self.last_change >= self.config.admission_cooldown_seconds):
            self.limit = max(1, self.limit - 1)
            self.last_change = now
            self.event(now, 'observed_ttft_pressure')

    def workload(self):
        count = len(self.running) + len(self.waiting)
        return 'idle' if count == 0 else 'latency' if count == 1 else 'throughput'

    def snapshot(self, now):
        self.refresh(now)
        return {'enabled': self.config.adaptive_admission, 'concurrency_limit': self.limit,
                'hard_concurrency_limit': self.hard_limit, 'active_sequences': self.active,
                'engine_hard_concurrency_limit': self.config.max_num_seqs,
                'active_requests': len(self.running), 'workload_objective': self.workload(),
                'resource_policy': resource_policy(self.config),
                'admission_recovery': admission_recovery(self.config, self.hard_limit),
                'waiting_requests': len(self.waiting), 'reserved_tokens': self.reserved_tokens,
                'token_budget': self.token_limit, 'hard_token_budget': self.hard_tokens,
                'context_hard_limit': self.config.max_model_len,
                'token_budget_is_device_capacity': False, 'kv_usage': self.kv_usage,
                'telemetry_age_seconds': None if self.metrics_at is None else max(0, now - self.metrics_at),
                'reason': self.reason, 'ttft_ewma_seconds': self.ttft_ewma,
                'counts': dict(self.counts), 'mtp': self.mtp, 'recent_decisions': list(self.events)}


def policy(config):
    """Stable configuration fingerprint, not a claim of device capacity."""
    names = ['max_num_seqs', 'max_model_len', 'max_output_tokens', 'adaptive_admission', 'serving_mode']
    names += [name for name in config.__dataclass_fields__ if name.startswith('admission_')]
    return {'schema': 1, 'settings': {name: getattr(config, name) for name in names},
            'admission_recovery': admission_recovery(config, concurrency_ceiling(config)),
            'runtime_hot_changes': False, 'device_capacity_measured': False}

"""Replay content-free synthetic pressure/arrival traces; not a GPU benchmark."""
import argparse
import heapq
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.admission import Admission, AdmissionError
from budian.config import Config


def replay(adaptive=True, trace=None):
    config = Config(max_num_seqs=8, admission_queue_size=32, admission_queue_timeout_seconds=30,
                    admission_long_concurrency=2 if adaptive else 8, adaptive_admission=adaptive)
    a = Admission(config, 0)
    if trace is None:
        rng = random.Random(42)
        trace = [{'arrival': i * .04, 'prompt_tokens': 16384 if i % 5 == 0 else 128,
                  'output_tokens': 64, 'duration': .9 if i % 5 == 0 else .18 + rng.random() * .04}
                 for i in range(400)]
    if not isinstance(trace, list) or not 1 <= len(trace) <= 10000:
        raise ValueError('trace must contain 1..10000 numeric-only records')
    for row in trace:
        if not isinstance(row, dict) or set(row) != {'arrival', 'prompt_tokens', 'output_tokens', 'duration'}:
            raise ValueError('trace accepts numeric scheduling fields only, never request content')
        if any(type(row[k]) not in {int, float} or not math.isfinite(row[k]) or row[k] < 0 for k in row):
            raise ValueError('trace values must be finite and nonnegative')
        if (type(row['prompt_tokens']) is not int or type(row['output_tokens']) is not int or
                not 0 < row['duration'] <= 3600 or row['arrival'] > 3600 or
                row['prompt_tokens'] + row['output_tokens'] > config.max_model_len):
            raise ValueError('trace exceeds bounded replay limits')
    trace = sorted(trace, key=lambda row: row['arrival'])
    live, requests, waits = [], {}, []
    index = 0
    now = 0
    tick = 0
    max_active = max_tokens = expired = 0
    started = time.perf_counter()
    while index < len(trace) or live or a.waiting:
        while live and live[0][0] <= now:
            _, number = heapq.heappop(live)
            a.finish(requests[number][0], now)
        while index < len(trace) and trace[index]['arrival'] <= now:
            row = trace[index]
            try:
                ticket = a.enqueue(1, row['prompt_tokens']+row['output_tokens'], row['prompt_tokens'], False, now)
                requests[ticket.number] = (ticket, row['duration'])
            except AdmissionError:
                pass
            index += 1
        if tick % 100 == 0:
            a.observe({'kv_cache_usage_perc': .96 if 2 <= now <= 6 else .35}, now)
        for ticket in list(a.waiting):
            if now - ticket.enqueued >= config.admission_queue_timeout_seconds:
                a.cancel_wait(ticket, 'expired_queue')
                expired += 1
        while a.waiting:
            candidate = a.choose(now)
            if candidate is None:
                break
            a.start(candidate, now)
            waits.append(now-candidate.enqueued)
            heapq.heappush(live, (now+requests[candidate.number][1], candidate.number))
        max_active, max_tokens = max(max_active, a.active), max(max_tokens, a.reserved_tokens)
        tick += 1
        now = tick / 100
        if now > 7500:
            raise AssertionError('replay failed to terminate')
    elapsed = time.perf_counter() - started
    if a.running or a.waiting or a.reserved_tokens:
        raise AssertionError('replay leaked reservations')
    accounted = a.counts['completed'] + a.counts['rejected_queue_full'] + a.counts['rejected_budget'] + expired
    if accounted != len(trace):
        raise AssertionError('replay lost an arrival without a terminal outcome')
    ordered = sorted(waits)
    return {'mode': 'adaptive' if adaptive else 'fixed_budget_bounded_queue', 'arrivals': len(trace),
            'counts': dict(a.counts), 'expired': expired, 'peak_active_sequences': max_active,
            'peak_reserved_logical_tokens': max_tokens, 'simulated_end_seconds': now,
            'simulated_queue_wait_p95_seconds': ordered[min(len(ordered)-1, int(len(ordered)*.95))] if ordered else None,
            'simulated_queue_wait_mean_seconds': statistics.mean(waits) if waits else None,
            'actual_replay_cpu_wall_seconds': elapsed, 'decisions': list(a.events), 'reservations_released': True,
            'every_arrival_accounted_for': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', help='optional bounded numeric-only synthetic trace JSON')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    trace = json.loads(Path(args.trace).read_text()) if args.trace else None
    result = {'results': [replay(False, trace), replay(True, trace)],
              'scope': 'deterministic numeric-only synthetic scheduling replay; durations and KV pressure are inputs, not measured inference; CPU wall measures controller/replay work, not GPU speedup'}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({r['mode']: {'completed': r['counts'].get('completed', 0),
                                'cpu_wall_seconds': r['actual_replay_cpu_wall_seconds']} for r in result['results']}))


if __name__ == '__main__':
    main()

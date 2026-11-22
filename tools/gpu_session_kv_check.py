"""Turn the vLLM offload counters into an explicit session-KV evidence record.

The observe mode only proves the spec was loaded; it does not prove that any
KV block moved. This tool compares two /metrics snapshots and requires an
actual GPU->CPU store, no allocation failures, and (when a serve log is given)
the SessionKVOffloadingSpec loading line.
"""
import argparse
import json
import sys


STORE = 'vllm:kv_offload_store_bytes_total'
LOAD = 'vllm:kv_offload_load_bytes_total'
FAILURES = 'vllm:kv_offload_allocation_failure_total'


def parse_metrics(text):
    totals = {}
    for line in (text or '').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        name, _, value = line.rpartition(' ')
        if not name:
            continue
        name = name.split('{', 1)[0]
        try:
            number = float(value)
        except ValueError:
            continue
        totals[name] = totals.get(name, 0.0) + number
    return totals


def check(before_text, after_text, serve_log=''):
    before, after = parse_metrics(before_text), parse_metrics(after_text)

    def delta(name):
        return after.get(name, 0.0) - before.get(name, 0.0)

    store, load, failures = delta(STORE), delta(LOAD), delta(FAILURES)
    spec_loaded = 'SessionKVOffloadingSpec' in (serve_log or '')
    result = {
        'spec_loaded': spec_loaded,
        'store_bytes': store,
        'load_bytes': load,
        'allocation_failures': failures,
        'd2h_observed': store > 0,
        'h2d_observed': load > 0,
        'ok': bool(spec_loaded and store > 0 and failures == 0),
        'note': 'observe mode proves movement, not per-session destruction; enforce is not wired',
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', default=None, help='earlier /metrics snapshot')
    parser.add_argument('--after', required=True, help='later /metrics snapshot')
    parser.add_argument('--serve-log', default=None)
    parser.add_argument('--output', default=None)
    args = parser.parse_args(argv)
    before = open(args.before, encoding='utf-8', errors='replace').read() if args.before else ''
    after = open(args.after, encoding='utf-8', errors='replace').read()
    log = open(args.serve_log, encoding='utf-8', errors='replace').read() if args.serve_log else ''
    result = check(before, after, log)
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(encoded + '\n')
    print(encoded)
    if result['allocation_failures'] > 0:
        return 2
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())

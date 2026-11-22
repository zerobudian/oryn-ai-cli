"""Compare paired MTP ON/OFF load runs without pretending correlation is causation.

Both runs must use the same input/output token targets and concurrency. The
comparison reports greedy-output hash equality per request index and the
throughput/TTFT ratios; a hash mismatch is surfaced, not hidden.
"""
import argparse
import json
import sys


METRICS = ('ttft_p50_seconds', 'ttft_p99_seconds', 'output_tokens_per_second',
           'total_tokens_per_second', 'wall_seconds', 'ok', 'requests')


def _ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def compare(on, off):
    for field in ('input_tokens_target', 'output_tokens', 'concurrency'):
        if on.get(field) != off.get(field):
            raise ValueError(f'runs differ on {field}: {on.get(field)!r} != {off.get(field)!r}')
    on_hashes = {row['index']: row['sha256'] for row in on.get('outputs') or []}
    off_hashes = {row['index']: row['sha256'] for row in off.get('outputs') or []}
    paired = sorted(set(on_hashes) & set(off_hashes))
    mismatched = [index for index in paired if on_hashes[index] != off_hashes[index]]
    return {
        'paired_requests': len(paired),
        'identical_outputs': bool(paired) and not mismatched,
        'mismatched_indexes': mismatched,
        'on': {name: on.get(name) for name in METRICS},
        'off': {name: off.get(name) for name in METRICS},
        'output_tps_ratio_on_over_off': _ratio(on.get('output_tokens_per_second'),
                                               off.get('output_tokens_per_second')),
        'total_tps_ratio_on_over_off': _ratio(on.get('total_tokens_per_second'),
                                              off.get('total_tokens_per_second')),
        'ttft_ratio_off_over_on': _ratio(off.get('ttft_p50_seconds'),
                                         on.get('ttft_p50_seconds')),
        'note': 'ratios are descriptive for this single paired run; they are not a quality claim',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--on', required=True, help='JSON from the MTP-enabled run')
    parser.add_argument('--off', required=True, help='JSON from the MTP-disabled run')
    parser.add_argument('--output', default=None)
    args = parser.parse_args(argv)
    with open(args.on, encoding='utf-8') as handle:
        on = json.load(handle)
    with open(args.off, encoding='utf-8') as handle:
        off = json.load(handle)
    result = compare(on, off)
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(encoded + '\n')
    print(encoded)
    return 0 if result['paired_requests'] else 1


if __name__ == '__main__':
    sys.exit(main())

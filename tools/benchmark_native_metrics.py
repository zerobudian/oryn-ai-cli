"""Synthetic CPU measurement of periodic native metric parsing, not inference."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.admission import metric_values
from budian.performance import NativeThroughput


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    text = ''.join(f'vllm:unrelated_metric_{index}{{engine="0"}} {index}\n' for index in range(1000))
    text += ('vllm:prompt_tokens_total{engine="0"} 100\n'
             'vllm:generation_tokens_total{engine="0"} 60\n'
             'vllm:spec_decode_num_draft_tokens_total{engine="0"} 40\n'
             'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 30\n'
             'vllm:kv_cache_usage_perc{engine="0"} 0.4\n')
    samples = {'admission_only': [], 'admission_and_throughput': []}
    for label in samples:
        tracker = NativeThroughput()
        for _ in range(7):
            start = time.perf_counter()
            for index in range(100):
                metric_values(text)
                if label == 'admission_and_throughput':
                    tracker.observe(text, index * 5)
            samples[label].append((time.perf_counter() - start) / 100)
    report = {'scope': 'Synthetic CPU parsing only; 1000 unrelated Prometheus lines; no GPU or inference throughput',
              'lines': len(text.splitlines()), 'bytes': len(text.encode()), 'rounds': 7,
              'iterations_per_round': 100, 'median_seconds_per_scrape': {k: statistics.median(v) for k, v in samples.items()},
              'raw_seconds_per_scrape': samples}
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'raw_seconds_per_scrape'}))


if __name__ == '__main__':
    main()

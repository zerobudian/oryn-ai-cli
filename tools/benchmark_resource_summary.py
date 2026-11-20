"""Reproducible CPU-only resource-summary microbenchmark; no GPU performance claim."""
import argparse
import json
from pathlib import Path
import sys
import time
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.dashboard import ResourceSummary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--samples', type=int, default=10000)
    args = parser.parse_args()
    if not 1 <= args.samples <= 1000000:
        parser.error('samples must be between 1 and 1000000')
    row = {'host': {'memory_total_bytes': 96 * 2**30, 'memory_available_bytes': 64 * 2**30,
                    'cpu_jiffies': [1000, 250]},
           'gpus': [{'index': 0, 'memory_used_mib': 16000, 'utilization_percent': 80,
                     'power_watts': 250}], 'gpu_signal': 'synthetic'}
    summary = ResourceSummary()
    tracemalloc.start()
    start = time.perf_counter()
    for index in range(args.samples):
        row['host']['cpu_jiffies'] = [1000 + index * 100, 250 + index * 40]
        summary.add(row)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result = {'scope': 'Synthetic CPU aggregation with tracemalloc enabled; excludes nvidia-smi, filesystem and inference',
              'samples': args.samples, 'elapsed_seconds': elapsed,
              'microseconds_per_sample': elapsed * 1e6 / args.samples, 'tracemalloc_peak_bytes': peak,
              'metric_series': len(summary.snapshot()['metrics'])}
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()

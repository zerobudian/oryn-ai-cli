"""Isolated CPU statistic-buffer comparison; no model, quantizer or GPU runs."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def worker(mode, elements):
    import torch
    from budian.conversion import roundtrip_error
    torch.set_num_threads(1)
    source = torch.ones(elements)
    actual = torch.full_like(source, 1.125)
    started = time.perf_counter()
    if mode == 'previous':
        difference = actual.double() - source.double()
        result = {'max_abs': difference.abs().max().item(),
                  'rmse': difference.square().mean().sqrt().item()}
    else:
        result = roundtrip_error(source, actual)
    return {'mode': mode, 'elements': elements, 'metrics': result,
            'elapsed_s': time.perf_counter() - started,
            'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=['previous', 'chunked'])
    parser.add_argument('--elements', type=int, default=20_000_000)
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.elements < 1:
        parser.error('elements must be positive')
    if args.worker:
        print(json.dumps(worker(args.worker, args.elements)))
        return
    if not args.output:
        parser.error('--output is required')
    results = []
    for mode in ('previous', 'chunked'):
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', mode,
                                 '--elements', str(args.elements)], capture_output=True, text=True, check=True, timeout=120)
        results.append(json.loads(result.stdout))
    if results[0]['metrics'] != results[1]['metrics']:
        raise AssertionError('statistic mismatch')
    Path(args.output).write_text(json.dumps({'results': results, 'metrics_match': True,
        'scope': 'separate Linux CPU processes, one constant synthetic tensor pair; RSS includes imports and inputs; no full conversion, model, NVFP4, GPU, kernel or throughput validation'}, indent=2)+'\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main()

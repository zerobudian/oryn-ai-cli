"""Compare exact pinned upstream CPU AV selector with single-step CPU work elision."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import tracemalloc
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian import av_cpu
from budian.upstream_patches import manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import numpy as np
    spec = manifest('av-cpu-costs')
    file = Path(args.upstream)/spec['path']
    if hashlib.sha256(file.read_bytes()).hexdigest() != spec['original_sha256']:
        raise ValueError('benchmark requires exact original upstream source')
    tree = ast.parse(file.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AdaptiveVerificationManager')
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_num_tokens')
    group = SimpleNamespace(broadcast_object=lambda value, src=0: value)
    scope = {'np': np, 'get_tp_group': lambda: group}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(file), 'exec'), scope)
    original = scope['get_num_tokens']
    av_cpu.np = np
    av_cpu.get_tp_group = lambda: group
    results = []
    for batch, steps in ((1, 1), (8, 1), (64, 1), (8, 4), (32, 8), (64, 32)):
        rng = np.random.default_rng(7)
        state = SimpleNamespace(cost_tables=(np.arange(batch+1,dtype=np.float64)+.2,
                                            np.arange(batch*(steps+4)+2,dtype=np.float64)*.1+.1),
            req_states=SimpleNamespace(req_id_to_index={str(i):i for i in range(batch)},
                num_computed_tokens_np=np.zeros(batch,dtype=np.int32),
                prefill_len=SimpleNamespace(np=np.ones(batch,dtype=np.int32))),
            _stale_confidences=[SimpleNamespace(np=rng.random((batch,steps),dtype=np.float32))],
            _stale_idx=0, num_speculative_steps=steps, num_bonus_tokens=1,
            _max_total_logits=batch*(steps+1))
        counts = {str(i): steps+1 for i in range(batch)}
        drafts = {str(i): list(range(steps)) for i in range(batch)}
        before, after = copy.deepcopy(state), copy.deepcopy(state)
        if original(before,counts,drafts) != av_cpu.get_num_tokens_cpu(after,counts,drafts) or before._batch_budget != after._batch_budget:
            raise AssertionError('CPU cost selection changed')
        row = {'batch': batch, 'draft_steps': steps, 'budget_and_plan_equal': True, 'modes': {}}
        modes = [('upstream', original), ('single_step_elision', av_cpu.get_num_tokens_cpu)]
        timings = {name: [] for name, _ in modes}
        cpu_times = {name: [] for name, _ in modes}
        for name, fn in modes:
            for _ in range(50):
                fn(state,counts,drafts)
        for repeat in range(7):
            for name, fn in modes if repeat % 2 == 0 else reversed(modes):
                start = time.perf_counter()
                cpu_start = time.process_time()
                for _ in range(1000):
                    fn(state,counts,drafts)
                cpu_times[name].append((time.process_time()-cpu_start)/1000)
                timings[name].append((time.perf_counter()-start)/1000)
        for name, fn in modes:
            tracemalloc.start()
            fn(state,counts,drafts)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            row['modes'][name] = {'median_wall_seconds_per_selection': statistics.median(timings[name]),
                                  'median_cpu_seconds_per_selection': statistics.median(cpu_times[name]),
                                  'traced_temporary_peak_bytes': peak, 'wall_samples': timings[name],
                                  'cpu_samples': cpu_times[name]}
        results.append(row)
    operation = []
    for batch in (1, 64):
        array = np.full((batch, 1), .9, dtype=np.float32)
        functions = [('upstream', lambda: np.cumprod(array.astype(np.float64), axis=1)),
                     ('single_step_elision', lambda: array.astype(np.float64))]
        samples = {name: [] for name, _ in functions}
        for repeat in range(7):
            for name, fn in functions if repeat % 2 == 0 else reversed(functions):
                start = time.process_time()
                for _ in range(10000):
                    fn()
                samples[name].append((time.process_time()-start)/10000)
        operation.append({'batch':batch, 'cpu_seconds_per_operation':
                          {name:statistics.median(values) for name,values in samples.items()}, 'samples':samples})
    result = {'upstream_commit':spec['upstream_commit'], 'source_sha256':spec['original_sha256'],
              'numpy':np.__version__, 'results':results,
              'single_step_probability_operation_only':operation,
              'scope':'actual pinned NumPy CPU selector with synthetic batch state and single-rank broadcast; allocations/timing only; no CUDA/Metal/Oryn, GPU speedup, MTP quality or NVFP4 validation'}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main()

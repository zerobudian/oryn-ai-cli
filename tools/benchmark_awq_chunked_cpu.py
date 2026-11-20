"""Compare pinned AWQ packing against an opt-in prototype on synthetic CPU tensors."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.upstream_patches import apply, manifest


def load(source, name, scope):
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<pinned-awq>', 'exec'), scope)
    return scope[name]


def worker(source, mode):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(48721)
    weight = torch.randint(-(2**31), 2**31, (8192, 128), dtype=torch.int32)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.long)
    if mode == 'original':
        scope = {'torch': torch, '_REVERSE_AWQ_PACK_ORDER': order.tolist(),
                 'PackedvLLMParameter': lambda **kw: SimpleNamespace(data=kw['data']),
                 'replace_parameter': lambda layer, name, value: setattr(layer, name, value)}
        convert = load(source, '_convert_awq_to_standard_format', scope)
    else:
        convert = load(source, '_oryn_repack_awq_chunked', {'torch': torch})
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    if mode == 'original':
        layer = SimpleNamespace(qweight=weight)
        convert(layer, 'qweight', None, 4)
        output = layer.qweight.data
    else:
        output = convert(weight, 8, shifts, 15, order)
    elapsed = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'mode': mode, 'seconds': elapsed, 'rss_high_water_before_kib': before,
            'rss_high_water_after_kib': after, 'rss_high_water_delta_kib': max(0, after-before),
            'output_sha256': hashlib.sha256(output.numpy().tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--worker', choices=['original', 'chunked'])
    parser.add_argument('--source')
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('RSS high-water units in this benchmark require Linux')
    if args.worker:
        print(json.dumps(worker(Path(args.source).read_text(), args.worker)))
        return
    root = Path(__file__).resolve().parents[1]
    spec = manifest('awq-sm89-chunked')
    with tempfile.TemporaryDirectory() as directory:
        checkout = Path(directory)
        target = checkout / spec['path']
        target.parent.mkdir(parents=True)
        with tarfile.open(root / 'upstream/archives/vllm-upstream.tar.gz') as archive:
            item = next(item for item in archive if item.name.endswith('/' + spec['path']))
            target.write_bytes(archive.extractfile(item).read())
        original = checkout / 'original.py'
        original.write_bytes(target.read_bytes())
        apply(checkout, 'apply', 'awq-sm89-chunked')
        runs = []
        for mode, path in (('original', original), ('chunked', target)):
            command = [sys.executable, __file__, '--output', '-', '--worker', mode, '--source', str(path)]
            result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
            runs.append(json.loads(result.stdout))
    if runs[0]['output_sha256'] != runs[1]['output_sha256']:
        raise ValueError('CPU output mismatch')
    report = {'scope': 'Synthetic CPU AWQ INT4 repack only; Linux RSS high-water changes are approximate; no GPU, model quality or inference throughput',
              'input_shape': [8192, 128], 'packed_dtype': 'int32', 'cpu_threads': 1,
              'upstream_sha256': spec['original_sha256'], 'patched_sha256': spec['patched_sha256'],
              'bitwise_equal': True, 'runs': runs}
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()

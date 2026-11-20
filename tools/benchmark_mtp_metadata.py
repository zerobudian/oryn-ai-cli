"""Compare local metadata scans, never an inference or hardware benchmark."""
import argparse
import json
from pathlib import Path
import statistics
import struct
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.model import inspect_model


def run():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'config.json').write_text('{"model_type":"fixture"}')
        header = json.dumps({'mtp.fc.weight': {'dtype':'BF16','shape':[16],'data_offsets':[0,32]}}).encode()
        (root / 'model.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + bytes(32))
        (root / 'tokenizer.json').write_bytes(b'x' * (8 * 1024 * 1024))
        samples = {'fingerprint': [], 'structural_only': []}
        for index in range(14):
            order = (('fingerprint', True), ('structural_only', False))
            for name, include in (order if index % 2 == 0 else reversed(order)):
                start = time.perf_counter()
                result = inspect_model(directory, include_fingerprint=include)
                duration = time.perf_counter() - start
                if 'mtp.fc.weight' not in result['tensors']:
                    raise AssertionError('metadata not inspected')
                if index >= 2:
                    samples[name].append(duration)
        return {'scope': 'CPU cached-file microbenchmark; synthetic tensor and 8MiB tokenizer; not GPU or inference',
                'samples': 12, 'median_seconds': {key: statistics.median(value) for key, value in samples.items()},
                'raw_seconds': samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='new JSON result file')
    args = parser.parse_args()
    with Path(args.output).open('x') as target:
        json.dump(run(), target, indent=2)
        target.write('\n')


if __name__ == '__main__':
    main()

"""Hash-bound, reversible edits to a separately unpacked vLLM source tree."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import stat
import tempfile


def manifest(name='mtp-sm120'):
    if name not in {'mtp-sm120', 'av-cpu-costs', 'awq-sm89-chunked', 'awq-moe-channel', 'session-kv-idle-wakeup',
                    'session-kv-ownership-events', 'session-kv-pool-events', 'qwen4-ple-checkpoint-compat'}:
        raise ValueError('unknown upstream patch name')
    return json.loads((Path(__file__).parent / f'patches/{name}.json').read_text())


def apply(root, action='check', name='mtp-sm120'):
    if action not in {'check', 'apply', 'revert'}:
        raise ValueError('invalid patch action')
    spec = manifest(name)
    root = Path(root).resolve(strict=True)
    path = root / spec['path']
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError('upstream patch target must be a regular file inside the source tree')
    mode = path.stat().st_mode
    if not stat.S_ISREG(mode):
        raise ValueError('upstream patch target must be a regular file')
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    state = 'original' if digest == spec['original_sha256'] else 'patched' if digest == spec['patched_sha256'] else 'unknown'
    if state == 'unknown':
        raise ValueError('unknown upstream file hash; refusing to patch or overwrite it')
    changed = action == 'apply' and state == 'original' or action == 'revert' and state == 'patched'
    if changed:
        text = content.decode('utf-8')
        changes = spec['replacements'] if action == 'apply' else reversed(spec['replacements'])
        for item in changes:
            before, after = (item['before'], item['after']) if action == 'apply' else (item['after'], item['before'])
            if text.count(before) != 1:
                raise ValueError('upstream patch context is ambiguous')
            text = text.replace(before, after)
        updated = text.encode('utf-8')
        expected = spec['patched_sha256'] if action == 'apply' else spec['original_sha256']
        if hashlib.sha256(updated).hexdigest() != expected:
            raise ValueError('patched/reverted source hash mismatch')
        temporary = None
        try:
            with tempfile.NamedTemporaryFile('wb', dir=path.parent, prefix='.oryn-patch-', delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(updated)
                stream.flush()
                os.fsync(stream.fileno())
                os.fchmod(stream.fileno(), stat.S_IMODE(mode) & 0o777)
            if path.is_symlink() or path.read_bytes() != content:
                raise ValueError('upstream source changed during patch preparation')
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        state = 'patched' if action == 'apply' else 'original'
        digest = expected
    return {'path': spec['path'], 'state': state, 'changed': bool(changed), 'sha256': digest,
            'upstream_commit': spec['upstream_commit'], 'gpu_validated': False, 'default_enabled': False}


def installed_support():
    roots = []
    try:
        distribution = importlib.metadata.distribution('vllm')
        roots.append(Path(distribution.locate_file('')))
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        spec = importlib.util.find_spec('vllm')
        if spec and spec.origin:
            roots.append(Path(spec.origin).parent.parent)
    except (ValueError, ImportError, OSError):
        pass
    for root in roots:
        try:
            if apply(root)['state'] == 'patched':
                return True
        except (OSError, ValueError):
            continue
    return False


def policy(config, hardware):
    if not config.mtp_nonblocking_confidence_copy:
        return {'enabled': False, 'problems': [], 'gpu_validated': False}
    from .optimization import selected_devices
    problems = []
    devices = selected_devices(hardware)[:config.tensor_parallel_size]
    if len(devices) != config.tensor_parallel_size or any(str(g.get('compute_capability')) != '12.0' for g in devices):
        problems.append('nonblocking MTP confidence copy is reserved for an all-SM120 device cohort')
    if not installed_support():
        problems.append('installed vLLM does not match the hash-bound nonblocking MTP patch')
    return {'enabled': not problems, 'problems': problems, 'gpu_validated': False,
            'status': 'experimental_opt_in', 'note': 'CPU state-machine validation does not establish CUDA ordering, quality or speedup'}

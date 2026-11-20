"""Retained environment releases with a bounded maintenance-window switch."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import httpx

from .credentials import api_key
from .runtime import process_ticks, write_metadata as atomic_metadata

PROBE = r'''
import hashlib, importlib.metadata, json, pathlib, sys
import budian
from budian.config import load
from dataclasses import asdict
root = pathlib.Path(budian.__file__).resolve().parent
files = {}
for path in sorted(root.rglob('*')):
    if path.is_file() and path.suffix in {'.py','.json','.js','.css','.html'}:
        files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
packages = sorted((d.metadata['Name'].lower(),d.version) for d in importlib.metadata.distributions() if d.metadata['Name'])
print(json.dumps({'python_version':sys.version,'packages':packages,'code_files':files,
                 'configuration':asdict(load(sys.argv[1]))}))
'''
RESERVED = ('host', 'port', 'backend_port', 'dashboard_host', 'dashboard_port', 'state_dir', 'api_key_env')
PHASES = {'initialized', 'staged', 'checking_current', 'stopping_current', 'starting_candidate',
          'committed', 'rolling_back', 'rolled_back', 'rollback_failed', 'interrupted', 'failed'}


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_metadata(path, value):
    atomic_metadata(path, value, durable=True)


def read_json(path, maximum=2 * 1024 * 1024):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError('missing or oversized deployment record')
    result = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(result, dict):
        raise ValueError('deployment record must be an object')
    return result


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def config_digest(path):
    value = json.dumps(read_json(path), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(value.encode()).hexdigest()


@contextmanager
def locked(root):
    root = Path(root).absolute()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    sync_directory(root.parent)
    fd = os.open(root / 'operation.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('another deployment operation is running') from exc
        yield root


def environment(python, config):
    try:
        result = subprocess.run([str(python), '-c', PROBE, str(config)], capture_output=True,
                                text=True, timeout=30, check=True)
        if len(result.stdout) > 2 * 1024 * 1024:
            raise ValueError('oversized environment probe')
        value = json.loads(result.stdout)
        if not isinstance(value, dict) or not isinstance(value.get('configuration'), dict):
            raise ValueError('invalid environment probe')
        return value
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError('candidate Python cannot load its Oryn configuration') from exc


def model_reference(config):
    repository = config['repository']
    root = Path(repository['path'])
    if not repository['path'] or not root.is_dir():
        raise ValueError('retained local model directory is required')
    files = {}
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        if path.suffix in {'.safetensors', '.bin'}:
            info = path.stat()
            files[path.name] = {'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}
        elif path.name in {'config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                           'generation_config.json', 'preprocessor_config.json', 'processor_config.json',
                           'hf_quant_config.json', 'quantize_config.json', 'quant_config.json',
                           'model.safetensors.index.json', 'chat_template.jinja'} or path.suffix in {'.model', '.tiktoken'}:
            files[path.name] = {'sha256': digest(path)}
    if not files or len(files) > 10000:
        raise ValueError('model metadata is missing or too large')
    return {'path': str(root), 'repo_id': repository['repo_id'], 'revision': repository['revision'],
            'files': files, 'weights_content_hashed': False}


def release(root, name):
    if not isinstance(name, str) or not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', name):
        raise ValueError('invalid release identifier')
    path = Path(root) / 'releases' / name
    manifest = read_json(path / 'manifest.json')
    checksum = (path / 'manifest.sha256').read_text().strip()
    if digest(path / 'manifest.json') != checksum or config_digest(path / 'config.json') != manifest['config_sha256']:
        raise ValueError('release manifest or configuration changed')
    return path, manifest


def verify_release(root, name):
    path, manifest = release(root, name)
    if digest(manifest['python']) != manifest['python_sha256']:
        raise ValueError('release Python executable changed')
    current = environment(manifest['python'], path / 'config.json')
    config = current.pop('configuration')
    if current != manifest['environment'] or model_reference(config) != manifest['model_reference']:
        raise ValueError('release code, dependencies or model reference changed')
    return path, manifest


def write_release(root, config_path, python, name=None):
    name = name or 'release-' + uuid.uuid4().hex[:16]
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', name):
        raise ValueError('invalid release identifier')
    python = Path(python).expanduser().absolute()
    values = environment(python, Path(config_path).absolute())
    configuration = values.pop('configuration')
    reference = model_reference(configuration)
    path = root / 'releases' / name
    path.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_metadata(path / 'config.json', configuration)
    manifest = {'schema': 1, 'python': str(python), 'python_sha256': digest(python),
                'config_sha256': config_digest(path / 'config.json'),
                'environment': values, 'model_reference': reference,
                'connection': {k: configuration[k] for k in (*RESERVED, 'served_model_name', 'max_output_tokens')},
                'created_at_unix': time.time()}
    write_metadata(path / 'manifest.json', manifest)
    checksum = path / 'manifest.sha256'
    with checksum.open('w') as stream:
        stream.write(digest(path / 'manifest.json') + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    checksum.chmod(0o600)
    sync_directory(path)
    sync_directory(path.parent)
    return name


def status(root, phase, reason=None):
    state = read_json(Path(root) / 'state.json')
    record = {'phase': phase, 'time_unix': time.time()}
    if reason:
        record['reason'] = reason
    write_metadata(Path(state['state_dir']) / 'deployment-status.json', record)


def initialize(config_path, root, service_name, python=None):
    with locked(root) as root:
        if (root / 'state.json').exists():
            raise ValueError('deployment already initialized')
        name = write_release(root, config_path, python or sys.executable)
        path, manifest = release(root, name)
        Path(manifest['connection']['state_dir']).mkdir(parents=True, exist_ok=True, mode=0o700)
        write_metadata(root / 'monitor-config.json', read_json(path / 'config.json'))
        write_metadata(root / 'state.json', {'schema': 1, 'active': name, 'previous': None,
                       'pending': None, 'service_name': service_name,
                       'state_dir': manifest['connection']['state_dir']})
        status(root, 'initialized')
    return {'root': str(root), 'active': name, 'initial_model_verified': False}


def stage(config_path, root, python, name=None):
    with locked(root) as root:
        state = read_json(root / 'state.json')
        if state.get('pending') is not None:
            raise ValueError('interrupted deployment recovery is pending')
        _, original = release(root, state['active'])
        name = write_release(root, config_path, python, name)
        _, candidate = release(root, name)
        if any(candidate['connection'][key] != original['connection'][key] for key in RESERVED):
            raise ValueError('candidate must preserve API, monitoring, credential and state locations')
        status(root, 'staged')
    return {'release': name, 'root': str(root), 'activated': False}


class SystemdManager:
    def __init__(self, name):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\.service', name):
            raise ValueError('invalid deployment service name')
        self.name = name

    def command(self, action):
        try:
            result = subprocess.run(['systemctl', '--user', action, self.name], capture_output=True, timeout=180)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f'systemd {action} did not complete') from exc
        if result.returncode:
            raise ValueError(f'systemd {action} failed')

    def stop(self):
        self.command('stop')

    def start(self):
        self.command('start')


def smoke(connection, key, timeout):
    host = connection['host']
    host = '127.0.0.1' if host == '0.0.0.0' else '::1' if host == '::' else host
    host = f'[{host}]' if ':' in host else host
    deadline = time.monotonic() + timeout
    with httpx.Client(base_url=f'http://{host}:{connection["port"]}', trust_env=False,
                      headers={'Authorization': f'Bearer {key}'}) as client:
        while time.monotonic() < deadline:
            try:
                remaining = min(3, max(.001, deadline - time.monotonic()))
                if client.get('/health', timeout=remaining).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(min(.5, max(0, deadline - time.monotonic())))
        else:
            raise ValueError('release health timeout')
        model = connection['served_model_name']
        result = client.get('/v1/models', timeout=max(.001, deadline - time.monotonic()))
        result.raise_for_status()
        if not any(row['id'] == model for row in result.json()['data']):
            raise ValueError('release model mismatch')
        result = client.post('/v1/chat/completions', json={
            'model': model, 'messages': [{'role': 'user', 'content': 'Reply OK.'}],
            'max_tokens': min(8, connection['max_output_tokens']), 'temperature': 0},
            timeout=max(.001, deadline - time.monotonic()))
        raw_completion = result.status_code in {400, 404, 405, 422, 501}
        if raw_completion:
            # Base models can expose raw generation without a chat template.
            # Only protocol rejection allows this separate maintenance probe;
            # execution errors must still fail the release check.
            result = client.post('/v1/completions', json={
                'model': model, 'prompt': 'Reply OK.',
                'max_tokens': min(8, connection['max_output_tokens']), 'temperature': 0},
                timeout=max(.001, deadline - time.monotonic()))
        result.raise_for_status()
        value = result.json()
        choice = value['choices'][0]
        message = choice if raw_completion else choice['message']
        fields = ('text',) if raw_completion else ('content', 'reasoning_content')
        tokens = value.get('usage', {}).get('completion_tokens')
        if not (any(isinstance(message.get(k), str) and message[k] for k in fields)
                or type(tokens) is int and tokens > 0):
            raise ValueError('release produced no tokens')


def owner_alive(pending):
    return (isinstance(pending, dict) and isinstance(pending.get('start_ticks'), str)
            and process_ticks(pending.get('pid')) == pending['start_ticks'])


def selected_release(root):
    state = read_json(Path(root) / 'state.json')
    pending = state.get('pending')
    return pending['release'] if owner_alive(pending) and pending.get('phase', 'candidate') == 'candidate' else state['active']


def recover_interrupted(root, restart=False, manager=None, timeout=600, cancelled=None):
    state = read_json(Path(root) / 'state.json')
    if state.get('pending') and not owner_alive(state['pending']):
        with locked(root) as root:
            state = read_json(root / 'state.json')
            if state.get('pending') and not owner_alive(state['pending']):
                state['pending'] = ({'release': state['active'], 'phase': 'recovering',
                                     'pid': os.getpid(), 'start_ticks': process_ticks(os.getpid())}
                                    if restart else None)
                write_metadata(root / 'state.json', state)
                status(root, 'interrupted', 'activation_owner_exited')
                if restart:
                    try:
                        _, manifest = verify_release(root, state['active'])
                        manager = manager or SystemdManager(state['service_name'])
                        if cancelled is not None and cancelled.is_set():
                            return
                        manager.stop()
                        manager.start()
                        connection = manifest['connection']
                        key = api_key(SimpleNamespace(state_dir=connection['state_dir'], api_key_env=connection['api_key_env']))
                        if not key:
                            raise ValueError('credential unavailable during recovery')
                        smoke(connection, key, timeout)
                    except Exception:
                        status(root, 'rollback_failed', 'previous_release_unavailable')
                        raise
                    finally:
                        state['pending'] = None
                        write_metadata(root / 'state.json', state)


def activate(root, name, timeout=600, manager=None, *, check_current=True):
    if not 0 < timeout <= 7200:
        raise ValueError('release timeout must be in (0,7200]')
    with locked(root) as root:
        state = read_json(root / 'state.json')
        if state.get('pending') is not None:
            raise ValueError('interrupted deployment recovery is pending')
        previous = state['active']
        _, old = verify_release(root, previous) if check_current else release(root, previous)
        _, candidate = verify_release(root, name)
        if any(candidate['connection'][k] != old['connection'][k] for k in RESERVED):
            raise ValueError('candidate changes reserved service locations')
        config = SimpleNamespace(state_dir=old['connection']['state_dir'], api_key_env=old['connection']['api_key_env'])
        key = api_key(config)
        if not key:
            raise ValueError('API credential unavailable for release verification')
        manager = manager or SystemdManager(state['service_name'])
        status(root, 'checking_current')
        if check_current:
            try:
                smoke(old['connection'], key, timeout)
            except Exception:
                status(root, 'failed', 'current_unhealthy')
                raise
        if name == previous:
            if not check_current:
                smoke(old['connection'], key, timeout)
            status(root, 'committed')
            return {'status': 'committed', 'active': previous, 'previous': state['previous'], 'already_active': True}
        state['pending'] = {'release': name, 'phase': 'stopping', 'pid': os.getpid(), 'start_ticks': process_ticks(os.getpid())}
        if state['pending']['start_ticks'] is None:
            raise ValueError('deployment owner process identity unavailable')
        write_metadata(root / 'state.json', state)
        try:
            status(root, 'stopping_current')
            manager.stop()
            state['pending']['phase'] = 'candidate'
            write_metadata(root / 'state.json', state)
            status(root, 'starting_candidate')
            manager.start()
            smoke(candidate['connection'], key, timeout)
            state.update(active=name, previous=previous, pending=None)
            write_metadata(root / 'state.json', state)
        except (Exception, KeyboardInterrupt):
            status(root, 'rolling_back', 'candidate_failed')
            # Stop before changing the pointer. A partially loaded CUDA process
            # must exit before the previous environment is started.
            try:
                manager.stop()
                state.update(active=previous, pending={
                    'release': previous, 'phase': 'recovering',
                    'pid': os.getpid(), 'start_ticks': process_ticks(os.getpid())})
                write_metadata(root / 'state.json', state)
                verify_release(root, previous)
                manager.start()
                smoke(old['connection'], key, timeout)
                state['pending'] = None
                write_metadata(root / 'state.json', state)
            except Exception:
                status(root, 'rollback_failed', 'previous_release_unavailable')
                raise ValueError('release failed and rollback requires intervention') from None
            status(root, 'rolled_back', 'candidate_failed')
            return {'status': 'rolled_back', 'active': previous, 'candidate': name}
        # The durable active pointer is authoritative. A later public-status
        # write failure must not accidentally roll back a confirmed release.
        status(root, 'committed', None if check_current else 'operator_rollback')
        return {'status': 'committed', 'active': name, 'previous': previous}


def run(root):
    root = Path(root).absolute()
    recover_interrupted(root)
    name = selected_release(root)
    path, manifest = verify_release(root, name)
    child = None
    stopping = False
    changed = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if child is not None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        child = subprocess.Popen([manifest['python'], '-m', 'budian.cli', '--config', str(path / 'config.json'), 'serve'],
                                 start_new_session=True)
        while child.poll() is None and not stopping:
            if selected_release(root) != name:
                changed = True
                stop(signal.SIGTERM, None)
                break
            time.sleep(.5)
        code = child.wait(timeout=150)
        return 1 if changed else 0 if stopping else code
    finally:
        if child is not None:
            stop(signal.SIGTERM, None)
            try:
                child.wait(timeout=150)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    args = parser.parse_args()
    try:
        code = run(args.root)
    except (OSError, ValueError, KeyError, TypeError):
        try:
            status(args.root, 'failed', 'release_verification_failed')
        except (OSError, ValueError, KeyError, TypeError):
            pass
        code = 2
    raise SystemExit(code)


if __name__ == '__main__':
    main()

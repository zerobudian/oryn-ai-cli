"""Operator-controlled recovery to a last-ready configuration, never a model swap."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .config import Config, Repository
from .model import json_object


def save_ready(config, execution):
    from .runtime import write_metadata
    value = asdict(config)
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    record = {'schema': 1, 'config': value, 'config_sha256': hashlib.sha256(encoded).hexdigest(),
              'execution_signature': execution.get('signature'), 'selected_gpus': execution.get('selected_gpus', []),
              'meaning': 'backend_loaded_and_gateway_bound_only', 'model_quality_verified': False,
              'hardware_performance_verified': False}
    write_metadata(Path(config.state_dir)/'last-ready.json', record)


def read_ready(config):
    path = Path(config.state_dir)/'last-ready.json'
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError('no bounded regular last-ready checkpoint available')
    record = json_object(path.read_text())
    if record.get('schema') != 1 or not isinstance(record.get('config'), dict):
        raise ValueError('invalid last-ready checkpoint')
    encoded = json.dumps(record['config'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != record.get('config_sha256'):
        raise ValueError('last-ready configuration hash mismatch')
    values = dict(record['config'])
    try:
        values['repository'] = Repository(**values.get('repository', {}))
        restored = Config(**values)
        restored.validate()
    except (TypeError, ValueError) as exc:
        raise ValueError('last-ready configuration is incompatible with this version') from exc
    return restored, record


def restore(config, output):
    restored, record = read_ready(config)
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=output.parent, prefix='.oryn-restore-', delete=False) as f:
            temporary = Path(f.name)
            json.dump(asdict(restored), f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        # A hard link publishes complete bytes without ever replacing output.
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {'output': str(output), 'config_sha256': record['config_sha256'], 'service_restarted': False,
            'note': 'review the recovered configuration and run preflight; readiness is not quality or performance acceptance'}

"""Generate a reviewable user-service unit; never install or start it."""
import os
from pathlib import Path
import sys


def _quote(value, *, exec_argument=False):
    value = str(value)
    if not value or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError('systemd unit paths must not contain control characters')
    value = value.replace('%', '%%').replace('\\', '\\\\').replace('"', '\\"')
    if exec_argument:
        value = value.replace('$', '$$')
    return '"' + value + '"'


def _path(value):
    value = str(value)
    if not value or value != value.strip() or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError('systemd path must not have control characters or leading/trailing whitespace')
    return value.replace('%', '%%')


def create(config_path, output_path, environment_file=None, executable=None):
    config = Path(config_path).expanduser().resolve(strict=True)
    if not config.is_file():
        raise ValueError('config must be an existing file')
    binary = Path(os.path.abspath(executable or sys.executable))
    if not binary.is_file():
        raise ValueError('Python executable must be an existing file')
    env = None
    if environment_file is not None:
        env = Path(environment_file).expanduser().resolve(strict=True)
        if not env.is_file():
            raise ValueError('environment file must be an existing file')
    # systemd does not expand environment variables in the executable name;
    # only the following arguments need dollar escaping.
    command = _quote(binary) + ' ' + ' '.join(
        _quote(arg, exec_argument=True) for arg in ('-m', 'budian.cli', '--config', config, 'serve'))
    unit = ('[Unit]\nDescription=Oryn local inference service\nAfter=network-online.target\n'
            'Wants=network-online.target\nStartLimitIntervalSec=300\nStartLimitBurst=5\n\n'
            '[Service]\nType=simple\nUMask=0077\n'
            f'WorkingDirectory={_path(config.parent)}\n'
            + (f'EnvironmentFile={_path(env)}\n' if env else '')
            + f'ExecStart={command}\nRestart=on-failure\nRestartSec=5\n'
            'KillMode=control-group\nTimeoutStopSec=150\n\n'
            '[Install]\nWantedBy=default.target\n')
    output = Path(output_path).expanduser()
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(unit)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return {'unit': str(output.resolve()), 'installed': False, 'started': False,
            'note': 'Review the unit; service manager availability and hardware are not validated.'}

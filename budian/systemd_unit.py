"""Generate service units and explicitly install independent inference/monitor units."""
import os
from pathlib import Path
import re
import subprocess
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


def create(config_path, output_path, environment_file=None, executable=None, *,
           external_dashboard=False, deployment_root=None, dashboard_only=False):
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
    arguments = ('-m', 'budian.cli', '--config', config, 'dashboard' if dashboard_only else 'serve')
    if deployment_root is not None and not dashboard_only:
        arguments = ('-m', 'budian.deployment', str(Path(deployment_root).absolute()))
    command = _quote(binary) + ' ' + ' '.join(_quote(arg, exec_argument=True) for arg in arguments)
    unit = ('[Unit]\nDescription=Oryn local inference service\nAfter=network-online.target\n'
            'Wants=network-online.target\nStartLimitIntervalSec=300\nStartLimitBurst=5\n\n'
            '[Service]\nType=simple\nUMask=0077\n'
            f'WorkingDirectory={_path(config.parent)}\n'
            + (f'EnvironmentFile={_path(env)}\n' if env else '')
            + ('Environment=ORYN_EXTERNAL_DASHBOARD=1\n' if external_dashboard else '')
            + (f'Environment={_quote("ORYN_DEPLOYMENT_ROOT=" + str(Path(deployment_root).absolute()))}\n'
               if dashboard_only and deployment_root is not None else '')
            + f'ExecStart={command}\nRestart=on-failure\nRestartSec=5\nRestartPreventExitStatus=2\n'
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


def install(config_path, name='oryn.service', environment_file=None, *, start=False):
    """Install new inference/monitor units for this user without replacing services."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\.service', name):
        raise ValueError('invalid service name')
    from .config import load
    config = load(config_path)
    if not config.repository.path:
        raise ValueError('configure and check the model before installing the service')
    def systemctl(*arguments):
        try:
            return subprocess.run(['systemctl', '--user', *arguments], capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f'systemctl {arguments[0]} could not complete') from exc
    check = systemctl('show-environment')
    if check.returncode:
        raise ValueError('systemd user manager is unavailable; use systemd-unit to generate a unit for the server')
    base = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config')
    if not base.is_absolute():
        raise ValueError('XDG_CONFIG_HOME must be absolute')
    directory = base / 'systemd/user'
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    monitor_name = name.removesuffix('.service') + '-monitor.service'
    monitor_target = directory / monitor_name
    if target.exists() or target.is_symlink() or monitor_target.exists() or monitor_target.is_symlink():
        raise FileExistsError('service or monitoring unit already exists')
    from .deployment import initialize
    root = Path(config.state_dir) / 'deployments' / name.removesuffix('.service')
    initialize(config_path, root, name)
    create(config_path, target, environment_file, external_dashboard=config.dashboard_port is not None,
           deployment_root=root)
    units = [name]
    if config.dashboard_port is not None:
        try:
            create(root / 'monitor-config.json', monitor_target, environment_file,
                   dashboard_only=True, deployment_root=root)
        except BaseException:
            target.unlink()
            raise
        units.append(monitor_name)
    # Once installed, keep the unit even if enable/start fails so the operator
    # can inspect and retry exactly this configuration.
    for action in (['daemon-reload'], ['enable', *units]):
        result = systemctl(*action)
        if result.returncode:
            raise ValueError(f'unit saved at {target}, but systemctl {action[0]} failed')
    if start:
        if len(units) == 2 and systemctl('start', monitor_name).returncode:
            raise ValueError(f'monitoring unit enabled at {monitor_target}, but start failed')
        result = systemctl('start', name)
        if result.returncode:
            raise ValueError(f'unit enabled at {target}, but start failed; inspect journalctl --user -u {name}')
    linger = None
    try:
        result = subprocess.run(['loginctl', 'show-user', str(os.getuid()), '--property=Linger', '--value'],
                                capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and result.stdout.strip() in {'yes', 'no'}:
            linger = result.stdout.strip() == 'yes'
    except (OSError, subprocess.SubprocessError):
        pass
    return {'unit': str(target), 'name': name, 'installed': True, 'enabled': True,
            'monitor_unit': str(monitor_target) if len(units) == 2 else None,
            'deployment_root': str(root),
            'start_requested': start, 'model_ready': False, 'linger_enabled': linger,
            'boot_setup': None if linger else 'loginctl enable-linger ' + str(os.getuid()),
            'note': 'Use the dashboard for model readiness. Linger is required for startup without an SSH login.'}

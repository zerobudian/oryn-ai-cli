import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from budian.cli import main
from budian.config import Config
from budian.systemd_unit import _quote, create, install


class SystemdUnitTests(unittest.TestCase):
    def test_installer_enables_existing_config_without_overwriting_or_exporting_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config()
            config.repository.path = str(root)
            path = root / 'config.json'
            config.save(path)
            calls = []
            original_run = subprocess.run
            def run(command, **kwargs):
                if '-c' in command:
                    return original_run(command, **kwargs)
                calls.append(command)
                return subprocess.CompletedProcess(command, 0, stdout='no\n')
            with patch.dict(os.environ, XDG_CONFIG_HOME=str(root)), \
                    patch('budian.systemd_unit.subprocess.run', side_effect=run):
                result = install(path, start=True)
                self.assertTrue(result['enabled'])
                self.assertFalse(result['model_ready'])
                self.assertFalse(result['linger_enabled'])
                unit = Path(result['unit'])
                self.assertIn('RestartPreventExitStatus=2', unit.read_text())
                self.assertIn('budian.deployment', unit.read_text())
                self.assertIn('ORYN_EXTERNAL_DASHBOARD=1', unit.read_text())
                monitor = Path(result['monitor_unit'])
                self.assertIn('dashboard', monitor.read_text())
                self.assertNotIn('PartOf=', monitor.read_text())
                self.assertNotIn('BindsTo=', monitor.read_text())
                self.assertIn(['systemctl', '--user', 'start', 'oryn-monitor.service'], calls)
                self.assertIn(['systemctl', '--user', 'start', 'oryn.service'], calls)
                before = unit.read_bytes()
                with self.assertRaises(FileExistsError):
                    install(path)
                self.assertEqual(unit.read_bytes(), before)
            with patch('budian.systemd_unit.subprocess.run', return_value=subprocess.CompletedProcess([], 1)):
                with self.assertRaisesRegex(ValueError, 'manager is unavailable'):
                    install(path, name='other.service')
            self.assertFalse((root / 'systemd/user/other.service').exists())

    def test_safe_quoting_and_control_characters(self):
        self.assertEqual(_quote('a% b$"\\', exec_argument=True), '"a%% b$$\\"\\\\"')
        with self.assertRaises(ValueError):
            _quote('line\nbreak')

    def test_cli_writes_unit_without_overwriting_and_preserves_venv_link(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'a % $ b'
            root.mkdir()
            config = root / 'config.json'
            Config().save(config)
            python = root / 'python'
            python.symlink_to('/usr/bin/python3')
            env = root / 'environment'
            env.write_text('BUDIAN_API_KEY=test\n')
            unit = root / 'oryn.service'
            result = create(config, unit, env, executable=python)
            data = unit.read_text()
            self.assertFalse(result['installed'])
            self.assertIn(str(python).replace('%', '%%'), data)
            self.assertIn('Restart=on-failure', data)
            self.assertIn('KillMode=control-group', data)
            self.assertNotIn('BUDIAN_API_KEY=test', data)
            self.assertEqual(unit.stat().st_mode & 0o777, 0o600)
            if shutil.which('systemd-analyze'):
                check = subprocess.run(['systemd-analyze', 'verify', str(unit)], capture_output=True, text=True)
                self.assertEqual(check.returncode, 0, check.stderr)
                monitor = root / 'monitor.service'
                create(config, monitor, env, executable=python, dashboard_only=True,
                       deployment_root=root / 'release state$%')
                check = subprocess.run(['systemd-analyze', 'verify', str(monitor)], capture_output=True, text=True)
                self.assertEqual(check.returncode, 0, check.stderr)
            with self.assertRaises(FileExistsError):
                create(config, unit, executable=python)
            self.assertEqual(unit.read_text(), data)
            second = root / 'other.service'
            with patch('sys.argv', ['oryn', '--config', str(config), 'systemd-unit', '--output', str(second)]), patch('builtins.print'):
                main()
            self.assertTrue(second.exists())

    def test_symlink_output_is_not_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'config.json'
            Config().save(config)
            existing = root / 'existing'
            existing.write_text('untouched')
            link = root / 'unit'
            os.symlink(existing, link)
            with self.assertRaises(FileExistsError):
                create(config, link)
            self.assertEqual(existing.read_text(), 'untouched')

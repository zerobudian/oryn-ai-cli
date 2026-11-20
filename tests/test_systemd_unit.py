import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from budian.cli import main
from budian.config import Config
from budian.systemd_unit import _quote, create


class SystemdUnitTests(unittest.TestCase):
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

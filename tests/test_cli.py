import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from budian.config import Config


class CliTests(unittest.TestCase):
    def test_invalid_config_change_preserves_saved_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "budian.json"
            Config().save(p)
            previous = p.read_bytes()
            r = subprocess.run([sys.executable, "-m", "budian.cli", "--config", str(p), "config", "set", "max_model_len", "131073"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(p.read_bytes(), previous)
            self.assertIn("error", json.loads(r.stderr))

    def test_configuration_works_without_model_and_reports_type_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "budian.json"
            Config().save(p)
            cmd = [sys.executable, "-m", "budian.cli", "--config", str(p), "config", "set"]
            r = subprocess.run(cmd + ["repository.repo_id", "owner/model"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(json.loads(p.read_text())["repository"]["repo_id"], "owner/model")
            r = subprocess.run(cmd + ["gpu_memory_utilization", "invalid"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertNotIn("Traceback", r.stderr)

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class AuditRunnerTests(unittest.TestCase):
    def test_full_audit_rejects_empty_skipped_or_expected_failure_suites(self):
        runner = Path(__file__).resolve().parents[1] / "tools/run_tests.py"
        cases = [
            ("", 1, 0, 0),
            ("    def test_ok(self): pass\n", 0, 1, 0),
            ("    @unittest.skip('missing numeric dependency')\n    def test_numeric(self): pass\n", 1, 1, 1),
            ("    @unittest.expectedFailure\n    def test_known_failure(self): self.fail()\n", 1, 1, 0),
            ("    def test_failure(self): self.fail()\n", 1, 1, 0),
        ]
        for body, status, count, skipped in cases:
            with self.subTest(body=body), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "test_fixture.py").write_text("import unittest\nclass Fixture(unittest.TestCase):\n" + (body or "    pass\n"))
                target = root / "result.json"
                result = subprocess.run([sys.executable, str(runner), "--start-directory", str(root),
                                         "--summary", str(target)], capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, status, result.stderr)
                summary = json.loads(target.read_text())
                self.assertEqual(summary["run"], count)
                self.assertEqual(len(summary["skipped"]), skipped)

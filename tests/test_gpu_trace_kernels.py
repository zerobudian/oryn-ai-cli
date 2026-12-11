import sqlite3
import tempfile
import unittest
from pathlib import Path

from tools.gpu_trace_kernels import collect


class GpuTraceTests(unittest.TestCase):
    def test_actual_launches_and_unmatched_roles_remain_unverified(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.sqlite'
            with sqlite3.connect(path) as db:
                db.execute('CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)')
                db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER)')
                db.executemany('INSERT INTO StringIds VALUES (?, ?)', [(1, 'qsa_test'), (2, 'moe_test')])
                db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?)',
                               [(0, 10, 1), (20, 35, 1), (40, 42, 2)])
            result = collect(path, {'qsa': '^qsa_', 'ple': '^ple_'})
            self.assertEqual(result['kernel_launches'], 3)
            self.assertEqual(result['roles']['qsa']['kernels'][0]['duration_ns'], 25)
            self.assertEqual(result['roles']['ple']['kernels'], [])
            self.assertFalse(result['precision_verified'])

    def test_rejects_non_trace_database_without_mutating_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'empty.sqlite'
            with sqlite3.connect(path):
                pass
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'not an nsys'):
                collect(path, {})
            self.assertEqual(path.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()

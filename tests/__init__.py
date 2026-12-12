"""Test package: sibling modules import each other by bare module name.

``python -m unittest tests.test_foo`` imports this package first, but puts only
the repository root on ``sys.path``.  The test suite shares helpers between
sibling files (``from test_core import fixture``); expose the test directory so
both the package-style and ``unittest discover`` invocations resolve them.
"""
import sys
from pathlib import Path

_TESTS = str(Path(__file__).resolve().parent)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

"""Static contract for the out-of-tree vLLM OffloadingSpec.

``budian/session_kv_spec.py`` imports vLLM, so it cannot be imported in this
environment. These tests parse its source instead and pin the wiring that the
GPU path depends on: the new step protocol's recurrent-state group detection
and the explicit non-support declaration for hybrid Mamba state.
"""
import ast
import logging
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest

SPEC_PATH = Path(__file__).resolve().parents[1] / 'budian' / 'session_kv_spec.py'


def _spec_tree():
    return ast.parse(SPEC_PATH.read_text(encoding='utf-8'))


def _class(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def _method(cls, name):
    return next(node for node in cls.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)


def _calls(node):
    return [child for child in ast.walk(node) if isinstance(child, ast.Call)]


def _callee(call):
    function = call.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        return function.attr
    return None


class SpecSourceTests(unittest.TestCase):
    def test_enforce_failure_is_not_silently_downgraded(self):
        native = object()
        class Base:
            def get_manager(self):
                return native
        def fail(*args, **kwargs):
            raise ValueError('missing evictors')
        namespace = {'CPUOffloadingSpec': Base, 'resolve_skip_groups': lambda *args: (),
                     'build_session_manager': fail, 'logger': logging.getLogger(__name__),
                     'os': os, 'time': time}
        code = ast.Module(body=[_class(_spec_tree(), 'SessionKVOffloadingSpec')], type_ignores=[])
        exec(compile(code, str(SPEC_PATH), 'exec'), namespace)
        instance = namespace['SessionKVOffloadingSpec']()
        instance.config = SimpleNamespace(groups=())
        instance.extra_config = {'session_kv_mode': 'enforce'}
        with self.assertLogs(__name__, level='ERROR'):
            with self.assertRaisesRegex(ValueError, 'missing evictors'):
                instance.get_manager()
            instance.extra_config = {'session_kv_mode': 'observe'}
            self.assertIs(instance.get_manager(), native)

    def test_spec_subclasses_the_cpu_offloading_spec(self):
        tree = _spec_tree()
        cls = _class(tree, 'SessionKVOffloadingSpec')
        self.assertEqual([ast.unparse(base) for base in cls.bases], ['CPUOffloadingSpec'])
        self.assertIn('get_manager', [node.name for node in cls.body
                                      if isinstance(node, ast.FunctionDef)])

    def test_get_manager_resolves_recurrent_state_groups_before_building(self):
        get_manager = _method(_class(_spec_tree(), 'SessionKVOffloadingSpec'), 'get_manager')
        calls = {_callee(call): call for call in _calls(get_manager)}
        self.assertIn('resolve_skip_groups', calls)
        resolve_call = calls['resolve_skip_groups']
        # extra config plus the offloading group configs are the detection inputs.
        sources = [ast.unparse(arg) for arg in resolve_call.args]
        self.assertIn('self.extra_config', sources)
        self.assertTrue(any('self.config' in source and 'groups' in source for source in sources))
        self.assertIn('build_session_manager', calls)
        kwargs = {keyword.arg: ast.unparse(keyword.value) for keyword in calls['build_session_manager'].keywords}
        self.assertEqual(kwargs.get('skip_groups'), 'skip_groups')

    def test_get_manager_declares_recurrent_state_as_unsupported(self):
        source = SPEC_PATH.read_text(encoding='utf-8')
        self.assertIn('recurrent/Mamba state', source)
        self.assertIn('not supported', source)
        get_manager = _method(_class(_spec_tree(), 'SessionKVOffloadingSpec'), 'get_manager')
        warnings = [call for call in _calls(get_manager)
                    if _callee(call) in ('warning', 'info', 'exception')]
        self.assertTrue(any(_callee(call) == 'warning' for call in warnings))

    def test_get_manager_still_falls_back_to_the_native_manager(self):
        get_manager = _method(_class(_spec_tree(), 'SessionKVOffloadingSpec'), 'get_manager')
        returns = [node.value for node in ast.walk(get_manager) if isinstance(node, ast.Return)]
        self.assertTrue(any(isinstance(value, ast.Name) and value.id == 'native' for value in returns))
        handlers = [node for node in ast.walk(get_manager) if isinstance(node, ast.ExceptHandler)]
        self.assertTrue(handlers)


if __name__ == '__main__':
    unittest.main()

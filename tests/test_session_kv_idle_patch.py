"""Exercise the actual pinned engine idle method with a simulated input queue.

This validates CPU control flow only; it does not establish GPU safety or turn
on session KV eviction.
"""
import ast
import contextlib
import logging
import queue
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from budian.upstream_patches import apply, manifest


class FakeQueue:
    def __init__(self, items=(), on_get=None):
        self.items = list(items)
        self.calls = []
        self.on_get = on_get

    def empty(self):
        return not self.items

    def get(self, block=True, timeout=None):
        self.calls.append((block, timeout))
        if self.items:
            return self.items.pop(0)
        if self.on_get:
            self.on_get()
        raise queue.Empty

    def get_nowait(self):
        return self.get(block=False)


class Engine:
    def __init__(self, connector=None, items=(), on_get=None, block=True):
        self.scheduler = SimpleNamespace(connector=connector)
        self.input_queue = FakeQueue(items, on_get)
        self.aborts_queue = queue.Queue()
        self._deferred_inputs = []
        self._reported_idle = False
        self.process_input_queue_block = block
        self.running = True
        self.work = False
        self.handled = []

    def has_work(self):
        return self.work

    def is_running(self):
        return self.running

    def _notify_idle_state_callbacks(self):
        pass

    def _report_idle(self, idle):
        self._reported_idle = idle

    def _handle_client_request(self, *request):
        self.handled.append(request)
        self.work = True


class IdlePatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        spec = manifest('session-kv-idle-wakeup')
        archive_path = Path(__file__).resolve().parents[1] / 'upstream/archives/vllm-upstream.tar.gz'
        with tarfile.open(archive_path) as archive:
            name = next(member.name for member in archive if member.name.endswith('/' + spec['path']))
            original = archive.extractfile(name).read()
        target = cls.root / spec['path']
        target.parent.mkdir(parents=True)
        target.write_bytes(original)
        apply(cls.root, 'apply', 'session-kv-idle-wakeup')
        tree = ast.parse(target.read_text())
        engine = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'EngineCoreProc')
        method = next(node for node in engine.body if isinstance(node, ast.FunctionDef)
                      and node.name == '_process_input_queue')
        watchdog = SimpleNamespace(disable=contextlib.nullcontext)
        scope = {'queue': queue, 'get_watch_dog': lambda: watchdog, 'time': SimpleNamespace(monotonic=lambda: 100),
                 'logger': logging.getLogger(__name__), 'DEBUG': logging.DEBUG}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<pinned-engine>', 'exec'), scope)
        cls.method = staticmethod(scope['_process_input_queue'])
        cls.target = target
        cls.original = original

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_applies_and_reverts_exactly(self):
        self.assertEqual(apply(self.root, 'check', 'session-kv-idle-wakeup')['state'], 'patched')
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / manifest('session-kv-idle-wakeup')['path']
            target.parent.mkdir(parents=True)
            target.write_bytes(self.original)
            self.assertTrue(apply(directory, 'apply', 'session-kv-idle-wakeup')['changed'])
            self.assertTrue(apply(directory, 'revert', 'session-kv-idle-wakeup')['changed'])
            self.assertEqual(target.read_bytes(), self.original)

    def test_disabled_connector_has_original_queue_behavior(self):
        engine = Engine(items=[('new', 1)])
        self.method(engine)
        self.assertEqual(engine.input_queue.calls, [(True, None)])
        self.assertEqual(engine.handled, [('new', 1)])

    def test_due_timer_executes_callback_on_engine_thread(self):
        calls = []
        connector = SimpleNamespace(oryn_idle_timeout=lambda: 0,
                                    oryn_on_idle_timeout=lambda: calls.append(threading.get_ident()) or True)
        engine = Engine(connector)
        self.method(engine)
        self.assertEqual(engine.input_queue.calls, [(True, 1.0)])
        self.assertEqual(calls, [threading.get_ident()])

    def test_due_timer_with_unadvanced_deadline_is_rate_limited(self):
        calls = []
        connector = SimpleNamespace(oryn_idle_timeout=lambda: 0,
                                    oryn_on_idle_timeout=lambda: calls.append(1) or True)
        engine = Engine(connector)
        self.method(engine)
        self.method(engine)
        self.assertEqual(engine.input_queue.calls, [(True, 1.0), (True, 1.0)])
        self.assertEqual(calls, [1, 1])

    def test_concurrent_queued_request_wins_over_idle_callback(self):
        calls = []
        connector = SimpleNamespace(oryn_idle_timeout=lambda: 10,
                                    oryn_on_idle_timeout=lambda: calls.append(1))
        engine = Engine(connector)
        engine.input_queue.on_get = lambda: engine.input_queue.items.append(('new', 1))
        self.method(engine)
        self.assertEqual(calls, [])
        self.assertEqual(engine.handled, [('new', 1)])

    def test_shutdown_and_disarmed_reset_do_not_fire_callback(self):
        calls = []
        connector = SimpleNamespace(oryn_idle_timeout=lambda: 3,
                                    oryn_on_idle_timeout=lambda: calls.append(1))
        engine = Engine(connector)
        engine.input_queue.on_get = lambda: setattr(engine, 'running', False)
        self.method(engine)
        self.assertEqual(calls, [])
        connector.oryn_idle_timeout = lambda: None
        other = Engine(connector)
        self.method(other)
        self.assertEqual(other.input_queue.calls, [(True, None)])
        self.assertEqual(calls, [])

    def test_callback_error_keeps_engine_alive_and_backs_off(self):
        calls = []
        def error():
            calls.append(1)
            raise RuntimeError('sweep failed')
        connector = SimpleNamespace(oryn_idle_timeout=lambda: 2, oryn_on_idle_timeout=error)
        engine = Engine(connector)
        with self.assertLogs(__name__, level='ERROR'):
            self.method(engine)
            self.method(engine)
        self.assertEqual(engine.input_queue.calls, [(True, 2), (True, 60.0)])
        self.assertEqual(len(calls), 2)
        self.assertEqual(engine._oryn_idle_retry_not_before, 160)

    def test_deadline_error_disarms_sweep_and_retries_without_blocking_input(self):
        calls = []
        def error():
            raise ValueError('sensitive content')
        connector = SimpleNamespace(oryn_idle_timeout=error,
                                    oryn_on_idle_timeout=lambda: calls.append(1))
        engine = Engine(connector)
        with self.assertLogs(__name__, level='ERROR') as logs:
            self.method(engine)
        self.assertNotIn('sensitive content', ' '.join(logs.output))
        self.assertEqual(engine.input_queue.calls, [(True, 60.0)])
        self.assertEqual(calls, [])
        engine.input_queue.items.append(('new', 1))
        with self.assertLogs(__name__, level='ERROR'):
            self.method(engine)
        self.assertEqual(engine.handled, [('new', 1)])

    def test_success_clears_previous_failure_backoff(self):
        connector = SimpleNamespace(oryn_idle_timeout=lambda: 0, oryn_on_idle_timeout=lambda: True)
        engine = Engine(connector)
        engine._oryn_idle_retry_not_before = 160
        self.method(engine)
        self.assertEqual(engine.input_queue.calls, [(True, 60)])
        self.assertEqual(engine._oryn_idle_retry_not_before, 0)

    def test_unconfirmed_sweep_is_backed_off_without_being_treated_as_success(self):
        connector = SimpleNamespace(oryn_idle_timeout=lambda: 0, oryn_on_idle_timeout=lambda: None)
        engine = Engine(connector)
        self.method(engine)
        self.method(engine)
        self.assertEqual(engine.input_queue.calls, [(True, 1.0), (True, 60.0)])
        self.assertEqual(engine._oryn_idle_retry_not_before, 160)

    def test_nonblocking_mode_and_partial_hook_do_not_start_timer(self):
        calls = []
        connector = SimpleNamespace(oryn_idle_timeout=lambda: 0,
                                    oryn_on_idle_timeout=lambda: calls.append(1))
        engine = Engine(connector, block=False)
        self.method(engine)
        self.assertEqual(engine.input_queue.calls, [(False, None)])
        self.assertEqual(calls, [])
        partial = Engine(SimpleNamespace(oryn_idle_timeout=lambda: 1))
        self.method(partial)
        self.assertEqual(partial.input_queue.calls, [(True, None)])

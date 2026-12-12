"""Pinned engine idle hook through the real observing connector and manager.

The connector and engine classes are extracted from their actual Python ASTs;
the native vLLM base and cache objects are CPU substitutes. No GPU eviction is
performed or claimed.
"""
import ast
import contextlib
import hashlib
import hmac
import logging
import queue
import secrets
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from budian.session_kv import BlockClaim, SessionKVRegistry
from budian.session_kv_manager import SessionAwareManager
from budian.session_kv_ownership import OwnershipIndex
from budian.session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker
from budian.upstream_patches import apply, manifest
from test_session_kv_idle_patch import Engine
from test_session_kv_manager import Clock, FakeStepNative


def connector_class():
    source = (Path(__file__).resolve().parents[1] / 'budian/session_kv_connector.py').read_text()
    definition = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef))

    class Base:
        def __init__(self, *_args):
            self.connector_scheduler = SimpleNamespace(manager=None)
            self.shutdown_called = False

        def shutdown(self):
            self.shutdown_called = True

    namespace = {'OffloadingConnector': Base, 'SessionAwareManager': SessionAwareManager,
                 'logger': logging.getLogger(__name__), 'OwnershipIndex': OwnershipIndex,
                 'hashlib': hashlib, 'hmac': hmac, 'secrets': secrets}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), '<connector>', 'exec'), namespace)
    return namespace['SessionKVObservingConnector']


class IdleIntegrationTests(unittest.TestCase):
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
        native_engine = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                             and node.name == 'EngineCoreProc')
        method = next(node for node in native_engine.body if isinstance(node, ast.FunctionDef)
                      and node.name == '_process_input_queue')
        scope = {'queue': queue, 'get_watch_dog': lambda: SimpleNamespace(disable=contextlib.nullcontext),
                 'logger': logging.getLogger(__name__), 'DEBUG': logging.DEBUG,
                 'time': SimpleNamespace(monotonic=lambda: 0)}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<pinned-engine>', 'exec'), scope)
        cls.engine_method = staticmethod(scope['_process_input_queue'])
        cls.connector_cls = connector_class()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        self.tracker = SessionRequestTracker(self.registry, self.clock, secret=b'fixture')
        self.gpu, self.cpu = [], []
        executor = SessionEvictionExecutor(self.registry, self.gpu.append, self.cpu.append, self.clock)
        self.manager = SessionAwareManager(FakeStepNative(), self.tracker, executor, self.clock, mode='observe')
        self.connector = self.connector_cls(None, None, None)
        self.connector.connector_scheduler = SimpleNamespace(manager=self.manager)

    def seed(self):
        self.tracker.start('r', 'session', now=0)
        self.tracker.touch('r', claims=(BlockClaim(7, 0),), now=0, keys=(b'key',))
        self.tracker.finish('r', now=0)
        return self.tracker.digest('session')

    def test_actual_engine_runs_due_observation_once_under_lock(self):
        digest = self.seed()
        engine = Engine(self.connector, on_get=lambda: self.clock.set(600))
        timeout_fn = self.manager.observe_idle_timeout
        observe_fn = self.manager.observe_idle_due

        def timeout_locked():
            self.assertTrue(self.manager.lock.locked())
            return timeout_fn()

        def observe_locked():
            self.assertTrue(self.manager.lock.locked())
            return observe_fn()

        with patch.object(self.manager, 'observe_idle_timeout', side_effect=timeout_locked), \
             patch.object(self.manager, 'observe_idle_due', side_effect=observe_locked):
            self.engine_method(engine)
        self.assertEqual(engine.input_queue.calls, [(True, 600)])
        self.assertEqual(self.manager.stats()['observed_plans'], 1)
        self.assertEqual(self.registry.get(digest).phase, 'gpu')
        self.assertEqual((self.gpu, self.cpu), ([], []))
        self.assertIsNone(self.connector.oryn_idle_timeout())
        engine.input_queue.on_get = None
        self.engine_method(engine)
        self.assertEqual(engine.input_queue.calls[-1], (True, None))
        self.assertEqual(self.manager.stats()['observed_plans'], 1)

    def test_new_request_before_timer_prevents_idle_observation(self):
        self.seed()
        engine = Engine(self.connector)
        def ready():
            self.clock.set(600)
            engine.input_queue.items.append(('new', 1))
        engine.input_queue.on_get = ready
        self.engine_method(engine)
        self.assertEqual(engine.handled, [('new', 1)])
        self.assertEqual(self.manager.stats()['observed_plans'], 0)

    def test_reset_and_shutdown_disarm_idle_deadline(self):
        self.seed()
        self.assertEqual(self.connector.oryn_idle_timeout(), 600)
        with patch.object(self.manager._native, 'reset_cache', return_value=None, create=True):
            self.manager.reset_cache()
        self.assertIsNone(self.connector.oryn_idle_timeout())
        self.seed()
        self.connector.shutdown()
        self.assertTrue(self.connector.shutdown_called)
        self.assertIsNone(self.connector.oryn_idle_timeout())
        self.assertTrue(self.connector.oryn_on_idle_timeout())
        self.assertEqual(self.manager.stats()['observed_plans'], 0)

    def test_busy_sessions_and_non_observe_managers_do_not_arm(self):
        self.tracker.start('r', 'session', now=0)
        self.tracker.touch('r', claims=(BlockClaim(7, 0),), now=0)
        self.assertIsNone(self.connector.oryn_idle_timeout())
        self.tracker.finish('r', now=0)
        self.assertEqual(self.connector.oryn_idle_timeout(), 600)
        self.manager._mode = 'enforce'
        self.assertIsNone(self.connector.oryn_idle_timeout())
        self.assertTrue(self.connector.oryn_on_idle_timeout())
        self.assertEqual((self.gpu, self.cpu), ([], []))

    def test_new_session_activity_rearms_only_its_new_revision(self):
        self.seed()
        self.clock.set(600)
        self.assertTrue(self.connector.oryn_on_idle_timeout())
        self.assertIsNone(self.connector.oryn_idle_timeout())
        self.tracker.start('next', 'session', now=601)
        self.tracker.finish('next', now=601)
        self.clock.set(601)
        self.assertEqual(self.connector.oryn_idle_timeout(), 600)
        self.clock.set(1201)
        self.assertTrue(self.connector.oryn_on_idle_timeout())
        self.assertEqual(self.manager.stats()['observed_plans'], 2)
        self.assertIsNone(self.connector.oryn_idle_timeout())

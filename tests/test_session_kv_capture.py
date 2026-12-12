import ast
import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from budian.session_kv_capture import capture_finished_blocks
from budian.session_kv import BlockClaim, SessionKVRegistry
from budian.session_kv_manager import SessionAwareManager
from budian.session_kv_ownership import OwnershipIndex
from budian.session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker
from test_session_kv_manager import Clock, FakeStepNative, context


class Pool:
    def __init__(self):
        self.blocks = [SimpleNamespace(block_id=0, block_hash=None, is_null=True),
                       SimpleNamespace(block_id=1, block_hash=b'private-primary', is_null=False),
                       SimpleNamespace(block_id=2, block_hash=b'pending', is_null=False)]
        self.cached_block_hashes_by_block = {1: {b'private-alias'}}
        self._unmaterialized_block_ids = {2}

    def evict_blocks(self, _ids):
        raise AssertionError('observation must not evict')


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.pool = Pool()
        groups = [SimpleNamespace(block_pool=self.pool),
                  SimpleNamespace(block_pool=self.pool),
                  SimpleNamespace(block_pool=Pool())]
        self.manager = SimpleNamespace(block_pool=self.pool,
                                       coordinator=SimpleNamespace(single_type_managers=groups))

    def test_only_materialized_attention_gpu_blocks_are_snapshotted(self):
        with patch('budian.session_kv_capture._matches_source', return_value=True):
            claims = capture_finished_blocks(self.manager, ([0, 1, 2], [1], [1]), (1,), 3)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].block_id, 1)
        self.assertEqual(claims[0].generation, 3)
        self.assertEqual(claims[0].aliases, frozenset((b'private-primary', b'private-alias')))
        self.assertNotIn('private', repr(claims))

    def test_unknown_source_or_changed_group_shape_fails_closed(self):
        with patch('budian.session_kv_capture._matches_source', return_value=False):
            with self.assertRaises(ValueError):
                capture_finished_blocks(self.manager, ([1], [], []), (), 0)
        with patch('budian.session_kv_capture._matches_source', return_value=True):
            with self.assertRaises(ValueError):
                capture_finished_blocks(self.manager, ([1],), (), 0)

    def test_recycled_block_id_is_not_snapshotted(self):
        self.pool.blocks[1].block_id = 9
        with patch('budian.session_kv_capture._matches_source', return_value=True):
            claims = capture_finished_blocks(self.manager, ([1], [], []), (), 0)
        self.assertEqual(claims, ())

    def test_capacity_and_alias_limits_bound_sensitive_snapshots(self):
        self.pool._unmaterialized_block_ids.clear()
        with patch('budian.session_kv_capture._matches_source', return_value=True):
            claims = capture_finished_blocks(self.manager, ([1, 2], [], []), (), 0, max_claims=1)
            self.assertEqual(len(claims), 1)
            self.pool.cached_block_hashes_by_block[1] = {bytes([i]) for i in range(9)}
            claims = capture_finished_blocks(self.manager, ([1], [], []), (), 0)
            self.assertEqual(claims, ())


class ManagerCaptureTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        tracker = SessionRequestTracker(self.registry, self.clock, secret=b'fixture')
        executor = SessionEvictionExecutor(self.registry, [].append, [].append, self.clock)
        self.manager = SessionAwareManager(FakeStepNative(), tracker, executor, self.clock,
                                           mode='observe')
        self.tracker = tracker

    def test_captures_for_the_same_session_after_request_finish(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        digest = self.tracker.digest('s1')
        self.manager.on_request_finished(ctx)
        claim = BlockClaim(1, 0, frozenset((b'private',)))
        with patch('budian.session_kv_capture.capture_finished_blocks', return_value=(claim,)):
            self.assertEqual(self.manager.observe_finished_blocks('r1', object(), ((),)), 1)
        self.assertEqual(self.registry.get(digest).claims[1], claim)

    def test_reset_invalidates_alias_snapshots_even_when_native_reset_fails(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        digest = self.tracker.digest('s1')
        self.registry.touch(digest, claims=(BlockClaim(1, 0, frozenset((b'private',))),))
        with patch.object(self.manager._native, 'reset_cache', side_effect=OSError('fail'), create=True):
            with self.assertRaises(OSError):
                self.manager.reset_cache()
        self.assertEqual(self.registry.generation, 1)
        self.assertIsNone(self.registry.get(digest))

    def test_reset_cannot_attach_old_active_request_to_new_session_generation(self):
        old = context(req_id='r-old')
        self.manager.on_new_request(old)
        digest = self.tracker.digest('s1')
        with patch.object(self.manager._native, 'reset_cache', return_value=None, create=True):
            self.manager.reset_cache()
        self.manager.on_new_request(context(req_id='r-new'))
        self.assertIsNone(self.tracker.digest_for('r-old'))
        with patch('budian.session_kv_capture.capture_finished_blocks') as capture:
            self.assertEqual(self.manager.observe_finished_blocks('r-old', object(), ((),)), 0)
            capture.assert_not_called()
        self.assertEqual(self.registry.get(digest).claims, {})


class ConnectorHookTests(ManagerCaptureTests):
    def test_pinned_engine_binds_the_same_manager_before_freeing_blocks(self):
        source = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/workspace/vllm-current')) / 'vllm'
        if not source.is_dir() and 'VLLM_NEW_SNAPSHOT' not in os.environ:
            self.skipTest('pinned vLLM source snapshot is unavailable')
        offload = (source / 'distributed/kv_transfer/kv_connector/v1/offloading_connector.py').read_text()
        engine = (source / 'v1/core/sched/scheduler.py').read_text()
        scheduler = (source / 'distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py').read_text()
        self.assertIn('self.manager: OffloadingManager = spec.get_manager()', scheduler)
        self.assertIn('self.connector_scheduler = OffloadingConnectorScheduler(', offload)
        self.assertIn('self.connector_scheduler.bind_core_block_ids(kv_cache_manager.get_block_ids)', offload)
        offload_tree = ast.parse(offload)
        connector_class = next(node for node in offload_tree.body
                               if isinstance(node, ast.ClassDef) and node.name == 'OffloadingConnector')
        self.assertIn('SupportsHMA', [ast.unparse(base) for base in connector_class.bases])
        tree = ast.parse(engine)
        scheduler_class = next(node for node in tree.body
                               if isinstance(node, ast.ClassDef) and node.name == 'Scheduler')
        finish = next(node for node in scheduler_class.body
                      if isinstance(node, ast.FunctionDef) and node.name == '_free_request')
        calls = [node for node in ast.walk(finish) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute)]
        connector = next(node for node in calls if node.func.attr == '_connector_finished')
        release = next(node for node in calls if node.func.attr == '_free_blocks')
        self.assertLess(connector.lineno, release.lineno)
        dispatch = next(node for node in scheduler_class.body
                        if isinstance(node, ast.FunctionDef) and node.name == '_connector_finished')
        self.assertIn('SupportsHMA', ast.unparse(dispatch))
        self.assertIn('request_finished_all_groups', ast.unparse(dispatch))

    def test_native_connector_result_and_scheduler_manager_are_preserved(self):
        source = (Path(__file__).resolve().parents[1] / 'budian/session_kv_connector.py').read_text()
        tree = ast.parse(source)
        definition = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        class Base:
            def __init__(self, _config, _role, _cache):
                self.connector_scheduler = SimpleNamespace(manager=None)
            def request_finished_all_groups(self, request, block_ids):
                self.called_with = (request, block_ids)
                return False, {'native': True}
        namespace = {'OffloadingConnector': Base, 'SessionAwareManager': SessionAwareManager,
                     'logger': logging.getLogger(__name__), 'OwnershipIndex': OwnershipIndex,
                     'hashlib': hashlib, 'hmac': hmac, 'secrets': secrets}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), '<connector>', 'exec'), namespace)
        connector = namespace['SessionKVObservingConnector'](None, None, None)
        connector.connector_scheduler = SimpleNamespace(manager=self.manager)
        connector._kv_cache_manager = object()
        request = SimpleNamespace(request_id='r1')
        self.manager.on_new_request(context())
        claim = BlockClaim(1, 0, frozenset((b'private',)))
        with patch('budian.session_kv_capture.capture_finished_blocks', return_value=(claim,)):
            result = connector.request_finished_all_groups(request, ([1],))
        self.assertEqual(result, (False, {'native': True}))
        self.assertEqual(connector.called_with, (request, ([1],)))
        self.assertEqual(self.registry.get(self.tracker.digest('s1')).claims[1], claim)
        with patch('budian.session_kv_capture.capture_finished_blocks',
                   side_effect=ValueError('private-hash')):
            with self.assertLogs(__name__, level='WARNING') as logs:
                connector.request_finished_all_groups(request, ([1],))
        self.assertNotIn('private-hash', ' '.join(logs.output))

    def test_finish_observes_cpu_copy_while_manager_lock_is_held(self):
        source = (Path(__file__).resolve().parents[1] / 'budian/session_kv_connector.py').read_text()
        definition = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef))
        class Base:
            def __init__(self, *_args):
                self.connector_scheduler = SimpleNamespace(manager=None)
            def request_finished_all_groups(self, request, block_ids):
                return False, None
        namespace = {'OffloadingConnector': Base, 'SessionAwareManager': SessionAwareManager,
                     'logger': logging.getLogger(__name__), 'OwnershipIndex': OwnershipIndex,
                     'hashlib': hashlib, 'hmac': hmac, 'secrets': secrets}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), '<connector>', 'exec'), namespace)
        connector = namespace['SessionKVObservingConnector'](None, None, None)
        connector.connector_scheduler = SimpleNamespace(manager=self.manager)
        connector._kv_cache_manager = object()
        connector._ownership_enabled = False
        self.manager.on_new_request(context())
        def observe(req_id, scheduler, kv_manager):
            self.assertTrue(self.manager.lock.locked())
            self.assertEqual(req_id, 'r1')
            self.assertIs(scheduler, connector.connector_scheduler)
            self.assertIs(kv_manager, connector._kv_cache_manager)
            return 0
        with patch.object(self.manager, 'observe_finished_blocks', return_value=0), \
             patch.object(self.manager, 'observe_finished_cpu_copies', side_effect=observe) as callback:
            self.assertEqual(connector.request_finished_all_groups(SimpleNamespace(request_id='r1'), ([],)),
                             (False, None))
        callback.assert_called_once()

    def test_ownership_hooks_preserve_native_return_and_reset_generation(self):
        source = (Path(__file__).resolve().parents[1] / 'budian/session_kv_connector.py').read_text()
        definition = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef))

        class Base:
            def __init__(self, *_args):
                self.connector_scheduler = SimpleNamespace(manager=None)

            def update_state_after_alloc(self, request, blocks, num_external_tokens):
                return ('native', num_external_tokens)

            def reset_cache(self):
                return 'reset-native'

        namespace = {'OffloadingConnector': Base, 'SessionAwareManager': SessionAwareManager,
                     'logger': logging.getLogger(__name__), 'OwnershipIndex': OwnershipIndex,
                     'hashlib': hashlib, 'hmac': hmac, 'secrets': secrets}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), '<connector>', 'exec'), namespace)
        connector = namespace['SessionKVObservingConnector'](None, None, None)
        pool = Pool()
        connector._kv_cache_manager = SimpleNamespace(
            block_pool=pool, coordinator=SimpleNamespace(single_type_managers=[SimpleNamespace(block_pool=pool)]))
        request = SimpleNamespace(request_id='request', kv_transfer_params={'_oryn_session': 'secret-session'})
        blocks = SimpleNamespace(blocks=([pool.blocks[1]],))
        self.assertEqual(connector.update_state_after_alloc(request, blocks, 7), ('native', 7))
        self.assertEqual(connector._ownership.stats()['blocks'], 1)
        self.assertFalse(connector._ownership.stats()['complete'])
        connector.oryn_ownership_event(request, blocks, 'preempted')
        self.assertEqual(connector._ownership.stats()['active_requests'], 0)
        connector.oryn_ownership_event(request, blocks, 'allocated')
        self.assertEqual(connector._ownership.stats()['active_requests'], 1)
        old_key = connector._ownership_key
        self.assertEqual(connector.reset_cache(), 'reset-native')
        self.assertNotEqual(connector._ownership_key, old_key)
        self.assertEqual(connector._ownership.stats()['blocks'], 0)
        self.assertFalse(connector._ownership.stats()['complete'])

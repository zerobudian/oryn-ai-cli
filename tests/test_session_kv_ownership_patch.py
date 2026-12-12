import ast
import hashlib
import hmac
import os
import secrets
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

from budian.session_kv_manager import SessionAwareManager
from budian.session_kv_ownership import OwnershipIndex
from budian.upstream_patches import apply, manifest


def _scheduler_class(tree):
    return next(node for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name == 'Scheduler')


def _method(scheduler, name):
    return next(node for node in scheduler.body if isinstance(node, ast.FunctionDef)
                and node.name == name)


def _event_calls(node):
    return [call for call in ast.walk(node) if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == '_oryn_ownership_event']


class SchedulerOwnershipPatchTests(unittest.TestCase):
    def test_pinned_scheduler_patch_round_trip_and_nonintrusive_hook(self):
        spec = manifest('session-kv-ownership-events')
        source_root = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/workspace/vllm-current'))
        source = source_root / spec['path']
        if not source.is_file() and 'VLLM_NEW_SNAPSHOT' not in os.environ:
            self.skipTest('pinned vLLM source snapshot is unavailable')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / spec['path']
            target.parent.mkdir(parents=True)
            target.write_bytes(source.read_bytes())
            self.assertEqual(apply(root, 'apply', 'session-kv-ownership-events')['state'], 'patched')
            tree = ast.parse(target.read_text())
            scheduler = _scheduler_class(tree)
            schedule = _method(scheduler, 'schedule')
            calls = _event_calls(schedule)
            events = [node.args[1].value for node in calls]
            self.assertEqual(events.count('allocated'), 2)
            self.assertEqual(events.count('started'), 1)
            self.assertEqual(events.count('hit'), 1)
            hit = next(node for node in calls if node.args[1].value == 'hit')
            self.assertEqual(ast.unparse(hit.args[2]), 'new_computed_blocks')
            allocations = [node for node in ast.walk(schedule) if isinstance(node, ast.Call)
                           and isinstance(node.func, ast.Attribute)
                           and node.func.attr == 'allocate_slots']
            self.assertTrue(allocations)
            self.assertLess(max(node.lineno for node in allocations), hit.lineno)

            preempt = _method(scheduler, '_preempt_request')
            calls = [node for node in ast.walk(preempt) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute)]
            event = next(node for node in calls if node.func.attr == '_oryn_ownership_event')
            free = next(node for node in calls if node.func.attr == '_free_request_blocks')
            self.assertEqual(event.args[1].value, 'preempted')
            self.assertLess(event.lineno, free.lineno)

            finish = _method(scheduler, '_free_blocks')
            calls = [node for node in ast.walk(finish) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute)]
            event = next(node for node in calls if node.func.attr == '_oryn_ownership_event')
            free = next(node for node in calls if node.func.attr == '_free_request_blocks')
            self.assertEqual(event.args[1].value, 'finished')
            self.assertLess(event.lineno, free.lineno)

            reset = _method(scheduler, 'reset_prefix_cache')
            calls = [node for node in ast.walk(reset) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute)]
            event = next(node for node in calls if node.func.attr == '_oryn_ownership_event')
            native = next(node for node in calls if node.func.attr == 'reset_prefix_cache')
            self.assertEqual(event.args[1].value, 'reset')
            self.assertIsInstance(event.args[0], ast.Constant)
            self.assertIsNone(event.args[0].value)
            self.assertLess(native.lineno, event.lineno)

            method = _method(scheduler, '_oryn_ownership_event')
            method.decorator_list = []
            events, warnings, incomplete = [], [], []
            namespace = {'Request': object,
                         'logger': types.SimpleNamespace(warning=warnings.append)}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                         '<pinned-scheduler>', 'exec'), namespace)
            connector = types.SimpleNamespace(
                oryn_ownership_event=lambda request, blocks, event: events.append((request, blocks, event)),
                oryn_ownership_incomplete=lambda: incomplete.append(True))
            request = types.SimpleNamespace(request_id='request')
            owner = types.SimpleNamespace(connector=connector,
                                          kv_cache_manager=types.SimpleNamespace(get_blocks=lambda _: 'blocks'))
            namespace['_oryn_ownership_event'](owner, request, 'allocated')
            self.assertEqual(events, [(request, 'blocks', 'allocated')])
            namespace['_oryn_ownership_event'](owner, request, 'preempted')
            self.assertEqual(events[-1], (request, None, 'preempted'))
            namespace['_oryn_ownership_event'](owner, request, 'started')
            self.assertEqual(events[-1], (request, None, 'started'))
            namespace['_oryn_ownership_event'](owner, request, 'hit', 'computed')
            self.assertEqual(events[-1], (request, 'computed', 'hit'))
            namespace['_oryn_ownership_event'](owner, request, 'finished')
            self.assertEqual(events[-1], (request, None, 'finished'))
            owner.kv_cache_manager.get_blocks = lambda _: (_ for _ in ()).throw(RuntimeError('private'))
            namespace['_oryn_ownership_event'](owner, None, 'reset')
            self.assertEqual(events[-1], (None, None, 'reset'))
            self.assertEqual(incomplete, [])
            namespace['_oryn_ownership_event'](owner, request, 'allocated')
            self.assertEqual(incomplete, [True])
            self.assertEqual(len(warnings), 1)
            self.assertNotIn('private', warnings[0])
            owner.connector = None
            namespace['_oryn_ownership_event'](owner, request, 'allocated')
            self.assertEqual(len(warnings), 1)
            self.assertEqual(apply(root, 'revert', 'session-kv-ownership-events')['state'], 'original')
            self.assertEqual(target.read_bytes(), source.read_bytes())


class FakePool:
    def __init__(self, aliases=(b'hash',)):
        self.blocks = {1: SimpleNamespace(block_id=1, block_hash=next(iter(aliases)),
                                          is_null=False)}
        self.cached_block_hashes_by_block = {1: set(aliases)}


class ConnectorOwnershipEventTests(unittest.TestCase):
    def connector(self, aliases=(b'hash',)):
        source = (Path(__file__).resolve().parents[1] / 'budian/session_kv_connector.py').read_text()
        definition = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef))

        class Base:
            def __init__(self, *_args):
                self.connector_scheduler = SimpleNamespace(manager=None)

            def update_state_after_alloc(self, request, blocks, num_external_tokens):
                return ('native', num_external_tokens)

            def request_finished_all_groups(self, request, block_ids):
                return (False, None)

            def reset_cache(self):
                return 'reset-native'

        namespace = {'OffloadingConnector': Base, 'OwnershipIndex': OwnershipIndex,
                     'SessionAwareManager': SessionAwareManager, 'hashlib': hashlib,
                     'hmac': hmac, 'secrets': secrets,
                     'logger': types.SimpleNamespace(warning=lambda *_args: None)}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), '<connector>', 'exec'),
             namespace)
        connector = namespace['SessionKVObservingConnector'](None, None, None)
        pool = FakePool(aliases)
        connector._kv_cache_manager = SimpleNamespace(
            block_pool=pool,
            coordinator=SimpleNamespace(single_type_managers=[SimpleNamespace(block_pool=pool)]))
        return connector, pool

    @staticmethod
    def blocks(pool):
        return SimpleNamespace(blocks=([pool.blocks[1]],))

    def test_anonymous_start_and_hit_are_counted_as_shared_owners(self):
        connector, pool = self.connector()
        request = SimpleNamespace(request_id='anonymous', kv_transfer_params={})
        connector.oryn_ownership_event(request, None, 'started')
        self.assertEqual(connector._ownership.stats()['active_requests'], 1)
        connector.oryn_ownership_event(request, self.blocks(pool), 'hit')
        self.assertEqual(connector._ownership.stats()['blocks'], 1)
        self.assertEqual(connector._ownership._blocks[1].owners, {None})
        connector.oryn_ownership_event(request, None, 'finished')
        self.assertEqual(connector._ownership.stats()['active_requests'], 0)
        self.assertFalse(connector._ownership.exclusively_idle(
            1, frozenset((b'hash',)), b'\x00' * 32))

    def test_hit_observes_computed_blocks_for_an_identified_session(self):
        connector, pool = self.connector()
        request = SimpleNamespace(request_id='request', kv_transfer_params={'_oryn_session': 'secret'})
        connector.oryn_ownership_event(request, None, 'started')
        connector.oryn_ownership_event(request, self.blocks(pool), 'hit')
        digest = connector._opaque(b'session\0', 'secret')
        self.assertEqual(connector._ownership._blocks[1].owners, {digest})
        self.assertEqual(connector._ownership.stats()['active_requests'], 1)

    def test_finished_releases_references_and_tolerates_the_native_finish_hook(self):
        connector, pool = self.connector()
        connector._ownership = OwnershipIndex(complete_from_empty_pool=True)
        request = SimpleNamespace(request_id='request', kv_transfer_params={'_oryn_session': 'secret'})
        connector.oryn_ownership_event(request, None, 'started')
        connector.oryn_ownership_event(request, self.blocks(pool), 'allocated')
        self.assertEqual(connector._ownership.stats()['active_requests'], 1)
        self.assertEqual(connector.request_finished_all_groups(request, ([1],)), (False, None))
        self.assertEqual(connector._ownership.stats()['active_requests'], 0)
        self.assertTrue(connector._ownership.stats()['complete'])
        connector.oryn_ownership_event(request, None, 'finished')
        self.assertTrue(connector._ownership.stats()['complete'])
        self.assertEqual(connector._ownership.stats()['active_requests'], 0)
        self.assertFalse(connector._oryn_released)

    def test_native_release_dedupe_memory_is_bounded_without_scheduler_events(self):
        connector, pool = self.connector()
        connector._oryn_released_limit = 2
        for index in range(4):
            request = SimpleNamespace(request_id=f'request-{index}', kv_transfer_params={})
            connector.oryn_ownership_event(request, None, 'started')
            connector.oryn_ownership_event(request, self.blocks(pool), 'allocated')
            connector.request_finished_all_groups(request, ([1],))
        self.assertLessEqual(len(connector._oryn_released), 2)

    def test_finished_event_without_native_hook_releases_references(self):
        connector, pool = self.connector()
        request = SimpleNamespace(request_id='request', kv_transfer_params={})
        connector.oryn_ownership_event(request, None, 'started')
        connector.oryn_ownership_event(request, self.blocks(pool), 'allocated')
        connector.oryn_ownership_event(request, None, 'finished')
        self.assertEqual(connector._ownership.stats()['active_requests'], 0)
        self.assertEqual(connector._ownership.stats()['blocks'], 1)

    def test_reset_clears_observations_and_rotates_the_key(self):
        connector, pool = self.connector()
        request = SimpleNamespace(request_id='request', kv_transfer_params={})
        connector.oryn_ownership_event(request, None, 'started')
        connector.oryn_ownership_event(request, self.blocks(pool), 'allocated')
        old_key = connector._ownership_key
        connector.oryn_ownership_event(None, None, 'reset')
        self.assertNotEqual(connector._ownership_key, old_key)
        self.assertEqual(connector._ownership.stats()['blocks'], 0)
        self.assertEqual(connector._ownership.stats()['active_requests'], 0)
        self.assertFalse(connector._ownership.stats()['complete'])

    def test_reset_discards_previously_complete_authority(self):
        connector, pool = self.connector()
        connector._ownership = OwnershipIndex(complete_from_empty_pool=True)
        request = SimpleNamespace(request_id='request', kv_transfer_params={'_oryn_session': 'secret'})
        connector.oryn_ownership_event(request, None, 'started')
        connector.oryn_ownership_event(request, self.blocks(pool), 'allocated')
        connector.oryn_ownership_event(request, None, 'finished')
        self.assertTrue(connector._ownership.stats()['complete'])
        connector.oryn_ownership_event(None, None, 'reset')
        self.assertFalse(connector._ownership.stats()['complete'])
        self.assertEqual(connector._ownership.stats()['blocks'], 0)
        fresh = SimpleNamespace(request_id='fresh', kv_transfer_params={'_oryn_session': 'secret'})
        connector.oryn_ownership_event(fresh, None, 'started')
        connector.oryn_ownership_event(fresh, self.blocks(pool), 'hit')
        connector.oryn_ownership_event(fresh, None, 'finished')
        self.assertFalse(connector._ownership.stats()['complete'])
        self.assertFalse(connector._ownership.exclusively_idle(
            1, frozenset((b'hash',)), connector._opaque(b'session\0', 'secret')))

    def test_native_reuse_is_applied_after_release(self):
        connector, pool = self.connector()
        request = SimpleNamespace(request_id='request', kv_transfer_params={})
        connector.oryn_ownership_event(request, None, 'started')
        connector.oryn_ownership_event(request, self.blocks(pool), 'allocated')
        connector.oryn_ownership_event(request, None, 'finished')
        connector._oryn_pool_event('reuse', pool.blocks[1])
        self.assertEqual(connector._ownership.stats()['blocks'], 0)

    def test_unobservable_event_fails_closed_without_raising(self):
        connector, _pool = self.connector()
        request = SimpleNamespace(request_id='request', kv_transfer_params={})
        connector.oryn_ownership_event(request, None, 'unknown')
        self.assertFalse(connector._ownership.stats()['complete'])
        self.assertFalse(connector._ownership_enabled)

        connector, pool = self.connector(tuple(bytes([byte]) for byte in range(9)))
        request = SimpleNamespace(request_id='request', kv_transfer_params={})
        connector.oryn_ownership_event(request, self.blocks(pool), 'hit')
        self.assertFalse(connector._ownership.stats()['complete'])
        self.assertFalse(connector._ownership_enabled)


if __name__ == '__main__':
    unittest.main()

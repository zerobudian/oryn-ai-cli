"""CPU contract test of patched pool methods with the actual Oryn observer.

The native methods run against Python test doubles; there is no GPU validation.
"""
import __future__
import ast
import hashlib
import hmac
import logging
import os
import secrets
import tempfile
import types
import unittest
from pathlib import Path

from budian.session_kv_cpu import _matches_source
from budian.session_kv_gpu import _POOL_OBSERVE_PATCH_SHA256, _POOL_SHA256
from budian.session_kv_manager import SessionAwareManager
from budian.session_kv_ownership import OwnershipIndex
from budian.upstream_patches import apply, manifest


class PoolPatchTests(unittest.TestCase):
    def test_scheduler_and_pool_patches_coexist_and_revert_independently(self):
        source_root = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/workspace/vllm-current'))
        names = ('session-kv-ownership-events', 'session-kv-pool-events')
        if not source_root.is_dir() and 'VLLM_NEW_SNAPSHOT' not in os.environ:
            self.skipTest('pinned vLLM source snapshot is unavailable')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in names:
                path = manifest(name)['path']
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((source_root / path).read_bytes())
            for name in names:
                self.assertEqual(apply(root, 'apply', name)['state'], 'patched')
            self.assertEqual(apply(root, 'revert', names[0])['state'], 'original')
            self.assertEqual(apply(root, 'check', names[1])['state'], 'patched')
            self.assertEqual(apply(root, 'revert', names[1])['state'], 'original')

    def test_patched_pool_with_actual_connector_and_hash_gate(self):
        spec = manifest('session-kv-pool-events')
        source = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/workspace/vllm-current')) / spec['path']
        if not source.is_file() and 'VLLM_NEW_SNAPSHOT' not in os.environ:
            self.skipTest('pinned vLLM source snapshot is unavailable')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / spec['path']
            target.parent.mkdir(parents=True)
            target.write_bytes(source.read_bytes())
            self.assertEqual(apply(root, 'apply', 'session-kv-pool-events')['state'], 'patched')
            tree = ast.parse(target.read_text())
            definition = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                              and node.name == 'BlockPool')
            keep = {'oryn_set_ownership_observer', '_oryn_ownership_event', 'get_new_blocks',
                    '_insert_block_hash', '_remove_cached_block_hashes', 'reset_prefix_cache', 'evict_blocks'}
            definition.body = [node for node in definition.body
                               if isinstance(node, ast.FunctionDef) and node.name in keep]
            scope = {'logger': logging.getLogger(__name__)}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[])),
                         str(target), 'exec', flags=__future__.annotations.compiler_flag), scope)
            Pool = scope['BlockPool']
            self.assertTrue(_matches_source(Pool.evict_blocks, _POOL_OBSERVE_PATCH_SHA256))
            self.assertFalse(_matches_source(Pool.evict_blocks, _POOL_SHA256))

            connector_source = Path(__file__).resolve().parents[1] / 'budian/session_kv_connector.py'
            connector_cls = next(node for node in ast.parse(connector_source.read_text()).body
                                 if isinstance(node, ast.ClassDef))

            class Base:
                def __init__(self, *_args):
                    self.connector_scheduler = types.SimpleNamespace(manager=None)

                def bind_kv_cache_manager(self, manager):
                    self._kv_cache_manager = manager

                def shutdown(self):
                    return 'native-shutdown'

            connector_scope = {'OffloadingConnector': Base, 'SessionAwareManager': SessionAwareManager,
                               'OwnershipIndex': OwnershipIndex, 'logger': logging.getLogger(__name__),
                               'hashlib': hashlib, 'hmac': hmac, 'secrets': secrets}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[connector_cls], type_ignores=[])),
                         '<connector>', 'exec'), connector_scope)

            class Block:
                block_id = 0
                block_hash = b'old'
                block_hash_num_tokens = 16
                ref_cnt = 0
                is_null = False

                def set_block_hash(self, value, num_tokens=None):
                    self.block_hash = value
                    self.block_hash_num_tokens = num_tokens

                def reset_hash(self):
                    self.block_hash = None
                    self.block_hash_num_tokens = None

            class HashMap:
                def contain(self, *_args):
                    return False

                def pop(self, *_args):
                    return True

                def insert(self, *_args):
                    return None

                def clear(self):
                    return None

            block = Block()
            pool = Pool()
            pool.blocks = [block]
            pool.cached_block_hashes_by_block = {}
            pool.cached_block_hash_to_block = HashMap()
            pool._unmaterialized_block_ids = set()
            pool._reuse_watchers = {}
            pool.enable_caching = True
            pool.enable_kv_cache_events = False
            pool.metrics_collector = None
            pool.free_block_queue = types.SimpleNamespace(popleft_n=lambda _: [block], reset_cached_head=lambda: None)
            pool.get_num_free_blocks = lambda: 1
            pool._maybe_evict_cached_block = lambda item: pool._remove_cached_block_hashes(item)
            pool.num_gpu_blocks = 2
            manager = types.SimpleNamespace(block_pool=pool,
                                            coordinator=types.SimpleNamespace(single_type_managers=[types.SimpleNamespace(block_pool=pool)]))
            connector = connector_scope['SessionKVObservingConnector'](None, None, None)
            connector.bind_kv_cache_manager(manager)
            request = types.SimpleNamespace(request_id='req', kv_transfer_params={'_oryn_session': 'session'})
            connector._observe_allocation(request, ([block],))
            connector.oryn_ownership_event(request, None, 'preempted')
            self.assertEqual(connector._ownership.stats()['blocks'], 1)
            self.assertEqual(pool.get_new_blocks(1), [block])
            self.assertEqual(connector._ownership.stats()['blocks'], 0)
            connector._observe_allocation(request, ([block],))
            pool._insert_block_hash(b'new', block, num_tokens=16)
            digest = connector._opaque(b'session\0', 'session')
            self.assertFalse(connector._ownership.exclusively_idle(0, frozenset((b'new',)), digest))
            self.assertTrue(pool.reset_prefix_cache())
            self.assertEqual(connector._ownership.stats()['blocks'], 0)
            self.assertFalse(connector._ownership.stats()['complete'])
            self.assertEqual(connector.shutdown(), 'native-shutdown')
            self.assertIsNone(pool._oryn_ownership_observer)
            block.ref_cnt = 0
            def failed_observer(_event, _block):
                raise RuntimeError('private-alias')
            pool.oryn_set_ownership_observer(failed_observer)
            with self.assertLogs(__name__, level='WARNING') as captured:
                self.assertEqual(pool.get_new_blocks(1), [block])
            self.assertNotIn('private-alias', ' '.join(captured.output))
            self.assertIsNone(pool._oryn_ownership_observer)
            self.assertEqual(apply(root, 'revert', 'session-kv-pool-events')['state'], 'original')
            self.assertTrue(_matches_source(Pool.evict_blocks, _POOL_SHA256))


if __name__ == '__main__':
    unittest.main()

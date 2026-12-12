import ast
import hashlib
import json
import os
from pathlib import Path
import tarfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from budian.session_kv import SessionKVRegistry
from budian.session_kv_copy_observation import observe_complete_copies
from budian.session_kv_manager import SessionAwareManager
from budian.session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker
from test_session_kv_manager import Clock, FakeStepNative


class Pool:
    def __init__(self):
        self.blocks = [SimpleNamespace(block_id=0, is_null=True)]
        self._unmaterialized_block_ids = set()

    def evict_blocks(self, _ids):
        raise AssertionError('observation must not evict')


class Policy:
    def __init__(self):
        self.chunks = {}

    def get(self, key):
        return self.chunks.get(key)

    def remove(self, _key):
        raise AssertionError('observation must not mutate CPU cache')


class Native:
    def __init__(self):
        self._policy = Policy()

    def lookup(self, *_args):
        raise AssertionError('read chunk state directly under native lock')


class RequestState:
    def __init__(self, config, req, groups):
        self.config, self.req, self.group_states = config, req, groups

    def num_offloadable_tokens(self, tokens):
        return min(tokens, self.req.num_tokens, len(self.req.block_hashes) * self.config.tokens_per_hash)

    def storable_chunks(self, group, state, tokens):
        return min(tokens // group.tokens_per_chunk, len(state.block_ids) // self.config.blocks_per_chunk,
                   len(state.offload_keys))


class Scheduler:
    pass


class KVManager:
    def get_block_ids(self, _req_id):
        return ([], [], self.block_ids)


class CopyObservationTests(unittest.TestCase):
    def setUp(self):
        self.pool = Pool()
        self.native = Native()
        self.group = SimpleNamespace(group_idx=2, tokens_per_block=16, tokens_per_chunk=32,
                                     sliding_window_size_in_chunks=None)
        self.config = SimpleNamespace(blocks_per_chunk=2, tokens_per_hash=16, kv_group_configs=(self.group,))
        hashes = [bytes([i]) * 32 for i in range(1, 5)]
        self.req = SimpleNamespace(request_id='request', block_hashes=hashes, num_computed_tokens=64, num_tokens=64)
        suffix = (2).to_bytes(4, 'big')
        for index, value in enumerate(hashes, start=1):
            self.pool.blocks.append(SimpleNamespace(block_id=index, is_null=False,
                                                     block_hash=value + suffix,
                                                     block_hash_num_tokens=index * 16))
        keys = [hashes[i] + suffix for i in (1, 3)]
        self.group_state = SimpleNamespace(block_ids=[1, 2, 3, 4], offload_keys=keys)
        self.state = RequestState(self.config, self.req, (self.group_state,))
        self.scheduler = Scheduler()
        self.scheduler.config = self.config
        self.scheduler.manager = self.native
        self.scheduler._job_statuses = {}
        self.scheduler._req_status = {'request': self.state}
        self.scheduler._reset_fence = {}
        self.scheduler._current_batch_load_jobs = {}
        self.scheduler._current_batch_jobs_to_flush = set()
        self.scheduler._current_batch_write_candidate_block_ids = set()
        self.scheduler._current_batch_sync_loads = set()
        self.scheduler._draining_req_ids = set()
        self.scheduler._chunks_being_loaded = None
        self.scheduler._offloading_enabled = True
        self.kv_manager = KVManager()
        self.kv_manager.block_pool = self.pool
        self.kv_manager.block_ids = self.group_state.block_ids
        self.kv_manager.coordinator = SimpleNamespace(
            single_type_managers=[None, None, SimpleNamespace(block_pool=self.pool)])
        self.scheduler._core_block_ids = self.kv_manager.get_block_ids
        self.native._policy.chunks = {key: SimpleNamespace(is_ready=True, invalidated=False, ref_cnt=0)
                                      for key in keys}
        self.source = patch('budian.session_kv_copy_observation._matches_source', return_value=True)
        self.source.start()
        self.addCleanup(self.source.stop)

    def snapshot(self, **kwargs):
        return observe_complete_copies(self.scheduler, self.native, self.kv_manager, 'request', **kwargs)

    def test_multiblock_chunks_are_bound_to_group_and_all_gpu_blocks(self):
        result = self.snapshot()
        self.assertEqual([copy.block_ids for copy in result.chunks], [(1, 2), (3, 4)])
        self.assertEqual([copy.group_id for copy in result.chunks], [2, 2])
        self.assertFalse(result.truncated)
        self.assertFalse(result.eviction_authorized)
        self.assertNotIn(repr(self.group_state.offload_keys[0]), repr(result))

    def test_single_block_per_chunk_uses_matching_boundary_key(self):
        self.config.blocks_per_chunk = 1
        self.group.tokens_per_chunk = 16
        suffix = (2).to_bytes(4, 'big')
        self.group_state.offload_keys = [value + suffix for value in self.req.block_hashes]
        self.native._policy.chunks = {key: SimpleNamespace(is_ready=True, invalidated=False, ref_cnt=0)
                                      for key in self.group_state.offload_keys}
        self.assertEqual([copy.block_ids for copy in self.snapshot().chunks], [(1,), (2,), (3,), (4,)])

    def test_partial_chunk_is_not_claimed(self):
        self.req.num_computed_tokens = 48
        self.assertEqual([copy.block_ids for copy in self.snapshot().chunks], [(1, 2)])
        self.req.num_computed_tokens = 15
        self.assertEqual(self.snapshot().chunks, ())

    def test_inflight_anywhere_or_missing_cpu_state_never_confirms_copy(self):
        self.scheduler._job_statuses[7] = SimpleNamespace(pending_count=1)
        self.assertEqual(self.snapshot().chunks, ())
        self.scheduler._job_statuses.clear()
        for key in self.group_state.offload_keys:
            chunk = self.native._policy.chunks[key]
            chunk.is_ready = False
            chunk.ref_cnt = -1
        self.assertEqual(self.snapshot().chunks, ())
        self.native._policy.chunks.clear()
        self.assertEqual(self.snapshot().chunks, ())

    def test_failed_invalidated_and_busy_cpu_chunks_are_excluded(self):
        a, b = (self.native._policy.chunks[key] for key in self.group_state.offload_keys)
        a.invalidated = True
        b.ref_cnt = 1
        self.assertEqual(self.snapshot().chunks, ())

    def test_reset_fences_and_current_batch_work_block_observation(self):
        for field, pending in (('_reset_fence', {9: 1}),
                               ('_current_batch_load_jobs', {9: object()}),
                               ('_current_batch_jobs_to_flush', {9}),
                               ('_current_batch_write_candidate_block_ids', {1}),
                               ('_current_batch_sync_loads', {'request'}),
                               ('_draining_req_ids', {'request'}),
                               ('_chunks_being_loaded', {b'key'})):
            with self.subTest(field=field):
                original = getattr(self.scheduler, field)
                setattr(self.scheduler, field, pending)
                self.assertEqual(self.snapshot().chunks, ())
                setattr(self.scheduler, field, original)
        self.scheduler._offloading_enabled = False
        self.assertEqual(self.snapshot().chunks, ())

    def test_null_recycled_partial_and_unmaterialized_gpu_blocks_exclude_whole_chunk(self):
        for mutation in ('null', 'recycled', 'partial', 'unmaterialized', 'wrong_hash', 'duplicate'):
            with self.subTest(mutation=mutation):
                self.setUp()
                if mutation == 'null':
                    self.group_state.block_ids[0] = 0
                elif mutation == 'recycled':
                    self.pool.blocks[1].block_id = 4
                elif mutation == 'partial':
                    self.pool.blocks[1].block_hash_num_tokens = 8
                elif mutation == 'unmaterialized':
                    self.pool._unmaterialized_block_ids.add(1)
                elif mutation == 'wrong_hash':
                    self.pool.blocks[1].block_hash = b'other' + (2).to_bytes(4, 'big')
                else:
                    self.group_state.block_ids[0] = 2
                self.assertEqual([copy.block_ids for copy in self.snapshot().chunks], [(3, 4)])

    def test_wrong_group_and_sliding_groups_are_not_mapped(self):
        self.group_state.offload_keys[0] = self.group_state.offload_keys[0][:-4] + (3).to_bytes(4, 'big')
        self.assertEqual([copy.block_ids for copy in self.snapshot().chunks], [(3, 4)])
        self.group.sliding_window_size_in_chunks = 1
        self.assertEqual(self.snapshot().chunks, ())

    def test_group_pool_and_authoritative_core_block_table_must_match(self):
        self.kv_manager.block_ids = [4, 2, 3, 4]
        self.assertEqual([copy.block_ids for copy in self.snapshot().chunks], [(3, 4)])
        self.kv_manager.coordinator.single_type_managers[2].block_pool = Pool()
        self.assertEqual(self.snapshot().chunks, ())
        self.scheduler._core_block_ids = KVManager().get_block_ids
        with self.assertRaisesRegex(ValueError, 'GPU cache manager is not bound'):
            self.snapshot()

    def test_source_mismatch_and_manager_mismatch_fail_closed(self):
        with patch('budian.session_kv_copy_observation._matches_source', return_value=False):
            with self.assertRaisesRegex(ValueError, 'source mismatch'):
                self.snapshot()
        self.scheduler.manager = object()
        with self.assertRaisesRegex(ValueError, 'not bound'):
            self.snapshot()

    def test_accepts_only_original_and_exact_observer_pool_patch(self):
        from budian.session_kv_copy_observation import _POOL_OBSERVE_PATCH_SHA256, _POOL_SHA256
        manifest_path = Path(__file__).resolve().parents[1] / 'budian/patches/session-kv-pool-events.json'
        spec = json.loads(manifest_path.read_text())
        self.assertEqual((spec['original_sha256'], spec['patched_sha256']),
                         (_POOL_SHA256, _POOL_OBSERVE_PATCH_SHA256))
        with patch('budian.session_kv_copy_observation._matches_source',
                   side_effect=lambda value, expected: value != self.pool.evict_blocks
                   or expected == _POOL_OBSERVE_PATCH_SHA256):
            self.assertEqual(len(self.snapshot().chunks), 2)

    def test_all_locked_source_hashes_match_preserved_vllm_archive(self):
        from budian.session_kv_copy_observation import (_KV_MANAGER_SHA256, _SCHEDULER_SHA256, _STATE_SHA256)
        expected = {
            'vllm/v1/core/kv_cache_manager.py': _KV_MANAGER_SHA256,
            'vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py': _SCHEDULER_SHA256,
            'vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py': _STATE_SHA256,
        }
        archive_path = Path(__file__).resolve().parents[1] / 'upstream/archives/vllm-upstream.tar.gz'
        with tarfile.open(archive_path) as archive:
            for relative, digest in expected.items():
                name = next(member.name for member in archive if member.name.endswith('/' + relative))
                self.assertEqual(hashlib.sha256(archive.extractfile(name).read()).hexdigest(), digest)

    def test_capacity_is_bounded_and_marks_partial_observation(self):
        limited = self.snapshot(max_chunks=1)
        self.assertTrue(limited.truncated)
        self.assertEqual(len(limited.chunks), 1)
        self.assertFalse(limited.eviction_authorized)

    def test_pinned_native_storable_chunks_uses_complete_chunk_floor(self):
        source = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/workspace/vllm-current')) / (
            'vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py')
        if not source.is_file():
            self.skipTest('pinned vLLM source snapshot unavailable')
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RequestOffloadState')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'storable_chunks')
        fn.returns = None
        for arg in fn.args.args:
            arg.annotation = None
        scope = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<pinned-vllm>', 'exec'), scope)
        self.assertEqual(scope['storable_chunks'](self.state, self.group, self.group_state, 48), 1)
        self.assertEqual(scope['storable_chunks'](self.state, self.group, self.group_state, 64), 2)

    def test_real_session_manager_counts_snapshot_only_for_tracked_observe_request(self):
        native = FakeStepNative()
        native._policy = self.native._policy
        clock = Clock()
        registry = SessionKVRegistry(clock)
        tracker = SessionRequestTracker(registry, clock, secret=b'fixture')
        executor = SessionEvictionExecutor(registry, lambda _ids: None, lambda _keys: None, clock)
        manager = SessionAwareManager(native, tracker, executor, clock, mode='observe')
        self.scheduler.manager = manager
        with manager.lock:
            self.assertEqual(manager.observe_finished_cpu_copies('request', self.scheduler, self.kv_manager), 0)
        tracker.start('request', 'session')
        with manager.lock:
            self.assertEqual(manager.observe_finished_cpu_copies('request', self.scheduler, self.kv_manager), 2)
        self.assertEqual(manager.stats()['observed_cpu_copy_chunks'], 2)
        self.assertEqual(registry.get(tracker.digest('session')).claims, {})
        self.assertEqual(tuple(registry.get(tracker.digest('session')).offload_keys), ())
        manager._mode = 'enforce'
        with manager.lock:
            self.assertEqual(manager.observe_finished_cpu_copies('request', self.scheduler, self.kv_manager), 0)
        self.assertEqual(manager.stats()['observed_cpu_copy_chunks'], 2)

"""GPU invalidation checks with the pinned pool method and synthetic blocks.

These tests do not allocate CUDA memory or prove scheduler/transfer ordering.
"""
import __future__
import ast
import hashlib
from pathlib import Path
import tarfile
import tempfile
from types import FunctionType
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from budian.session_kv_cpu import _matches_source
from budian.session_kv_gpu import _BLOCK_SHA256, _POOL_SHA256, gpu_reclaimer


class GPUReclaimerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with tarfile.open(root / 'upstream/archives/vllm-upstream.tar.gz') as archive:
            member = next(item for item in archive if item.name.endswith('/vllm/v1/core/block_pool.py'))
            source = archive.extractfile(member).read()
            tree = ast.parse(source)
        cls.source = source
        pool = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'BlockPool')
        method = next(x for x in pool.body if isinstance(x, ast.FunctionDef) and x.name == 'evict_blocks')
        scope = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<pinned-pool>', 'exec',
                     flags=__future__.annotations.compiler_flag), scope)
        cls.evict = staticmethod(scope['evict_blocks'])

    def setUp(self):
        evict = self.evict
        class Pool:
            evict_blocks = evict

            def __init__(self):
                self.blocks = [SimpleNamespace(block_id=0, block_hash=b'primary', ref_cnt=0, is_null=False),
                               SimpleNamespace(block_id=1, block_hash=b'other', ref_cnt=0, is_null=False)]
                self.cached_block_hashes_by_block = {0: {b'partial'}}
                self._unmaterialized_block_ids = set()
                self.removed = []

            def _maybe_evict_cached_block(self, block):
                self.removed.append(block.block_id)
                block.block_hash = None
                self.cached_block_hashes_by_block.pop(block.block_id, None)
        self.pool = Pool()
        source_gate = patch('budian.session_kv_gpu._matches_source', return_value=True)
        source_gate.start()
        self.addCleanup(source_gate.stop)
        self.claims = {0: frozenset((b'primary', b'partial')), 1: frozenset((b'other',))}

    def test_matching_idle_blocks_remove_all_aliases(self):
        gpu_reclaimer(self.pool, lambda block_id, aliases: True)(self.claims)
        self.assertEqual(set(self.pool.removed), {0, 1})
        self.assertEqual(self.pool.cached_block_hashes_by_block, {})
        self.assertTrue(all(block.block_hash is None for block in self.pool.blocks))

    def test_reuse_alias_change_or_busy_block_does_not_touch_the_batch(self):
        for mutation in ('reused', 'alias', 'active', 'unmaterialized', 'null', 'transfer'):
            with self.subTest(mutation=mutation):
                self.pool.blocks[1].block_hash = b'new' if mutation == 'reused' else b'other'
                self.pool.blocks[1].ref_cnt = int(mutation == 'active')
                self.pool.blocks[1].is_null = mutation == 'null'
                self.pool._unmaterialized_block_ids = {1} if mutation == 'unmaterialized' else set()
                self.pool.cached_block_hashes_by_block = {0: {b'partial', b'extra'}} if mutation == 'alias' else {0: {b'partial'}}
                can_evict = lambda block_id, aliases: not (mutation == 'transfer' and block_id == 1)
                with self.assertRaises(RuntimeError):
                    gpu_reclaimer(self.pool, can_evict)(self.claims)
                self.assertEqual(self.pool.removed, [])
                self.assertEqual(self.pool.blocks[0].block_hash, b'primary')

    def test_bad_source_snapshot_and_invalid_claims_fail_closed(self):
        with patch('budian.session_kv_gpu._matches_source', return_value=False):
            with self.assertRaises(ValueError):
                gpu_reclaimer(self.pool, lambda block_id, aliases: True)
        drop = gpu_reclaimer(self.pool, lambda block_id, aliases: True)
        for claims in ({-1: frozenset((b'x',))}, {2: frozenset((b'x',))}, {0: frozenset()}):
            with self.subTest(claims=claims), self.assertRaises(ValueError):
                drop(claims)
        self.assertEqual(self.pool.removed, [])

    def test_pool_source_gate_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'block_pool.py'
            path.write_bytes(self.source)
            function = lambda: None
            function = FunctionType(function.__code__.replace(co_filename=str(path)), {})
            self.assertTrue(_matches_source(function, _POOL_SHA256))
            path.write_bytes(self.source + b'\n# altered\n')
            self.assertFalse(_matches_source(function, _POOL_SHA256))

    def test_block_metadata_hash_matches_the_preserved_archive(self):
        root = Path(__file__).resolve().parents[1]
        with tarfile.open(root / 'upstream/archives/vllm-upstream.tar.gz') as archive:
            member = next(item for item in archive if item.name.endswith('/vllm/v1/core/kv_cache_utils.py'))
            self.assertEqual(hashlib.sha256(archive.extractfile(member).read()).hexdigest(), _BLOCK_SHA256)


if __name__ == '__main__':
    unittest.main()

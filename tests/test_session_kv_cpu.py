"""CPU reclaimer contract against the pinned manager's extracted method.

No vLLM import or GPU is involved; the surrounding manager and LRU are fakes.
"""
import __future__
import ast
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
from types import FunctionType
import unittest
from unittest.mock import patch

from budian.session_kv_cpu import _CHUNK_SHA256, _LRU_SHA256, _MANAGER_SHA256, _matches_source, cpu_reclaimer

class Policy:
    def __init__(self, chunks):
        self.chunks = chunks

    def get(self, key):
        return self.chunks.get(key)

    def remove(self, key):
        del self.chunks[key]


def make_native(invalidate):
    class Native:
        _invalidate = invalidate

        def __init__(self):
            self._policy = Policy({})
            self._num_evictable_cache_chunks = 0
            self.removed = []
            self.events = []

        def _remove_chunk(self, key, chunk):
            self._policy.remove(key)
            self.removed.append(chunk.chunk_id)

        def _add_removed_event(self, keys):
            self.events.extend(keys)

    return Native()


def chunk(index, refs=0, retained=False, invalidated=False):
    return SimpleNamespace(chunk_id=index, ref_cnt=refs, is_ready=refs >= 0,
                           retained=retained, invalidated=invalidated)


class CPUReclaimerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read the exact source locked into the repository, independent of a
        # locally installed vLLM package or a hard-coded extraction location.
        import tarfile
        root = Path(__file__).resolve().parents[1]
        with tarfile.open(root / 'upstream/archives/vllm-upstream.tar.gz') as archive:
            member = next(item for item in archive if item.name.endswith('/vllm/v1/kv_offload/cpu/manager.py'))
            source = archive.extractfile(member).read().decode()
        cls.source = source
        tree = ast.parse(source)
        manager = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'CPUOffloadingManager')
        method = next(x for x in manager.body if isinstance(x, ast.FunctionDef) and x.name == '_invalidate')
        scope = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<pinned-native>', 'exec',
                     flags=__future__.annotations.compiler_flag), scope)
        cls.invalidate = staticmethod(scope['_invalidate'])

    def setUp(self):
        self.native = make_native(self.invalidate)
        self.source_gate = patch('budian.session_kv_cpu._matches_source', return_value=True)
        self.source_gate.start()
        self.addCleanup(self.source_gate.stop)

    def test_reclaims_ready_exclusive_chunks_and_emits_native_events(self):
        self.native._policy.chunks.update(a=chunk(4), b=chunk(5))
        self.native._num_evictable_cache_chunks = 2
        drop = cpu_reclaimer(self.native, lambda key: True)
        drop(('a', 'b', 'a', 'missing'))
        self.assertEqual(self.native._policy.chunks, {})
        self.assertEqual(self.native._num_evictable_cache_chunks, 0)
        self.assertEqual(self.native.removed, [4, 5])
        self.assertEqual(self.native.events, ['a', 'b'])

    def test_busy_pending_retained_or_shared_blocks_the_entire_batch(self):
        for unsafe in (chunk(2, refs=1), chunk(2, refs=-1), chunk(2, retained=True),
                       chunk(2, invalidated=True), chunk(2)):
            self.native._policy.chunks = {'a': chunk(1), 'b': unsafe}
            self.native._num_evictable_cache_chunks = 2
            drop = cpu_reclaimer(self.native, lambda key: key != 'b' if unsafe.ref_cnt == 0
                                 and not unsafe.retained and not unsafe.invalidated else True)
            with self.assertRaises(RuntimeError):
                drop(('a', 'b'))
            self.assertEqual(set(self.native._policy.chunks), {'a', 'b'})
            self.assertEqual(self.native._num_evictable_cache_chunks, 2)
            self.assertEqual(self.native.events, [])

    def test_unknown_source_and_missing_ownership_are_rejected(self):
        with self.assertRaises(ValueError):
            cpu_reclaimer(self.native, None)
        with patch('budian.session_kv_cpu._matches_source', return_value=False):
            with self.assertRaises(ValueError):
                cpu_reclaimer(self.native, lambda key: True)

    def test_source_gate_accepts_only_the_pinned_file_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manager.py'
            path.write_text(self.source)
            function = lambda: None
            function = FunctionType(function.__code__.replace(co_filename=str(path)), {})
            self.assertTrue(_matches_source(function, _MANAGER_SHA256))
            path.write_text(self.source + '\n# changed\n')
            self.assertFalse(_matches_source(function, _MANAGER_SHA256))

    def test_source_contract_hashes_match_the_preserved_archive(self):
        import tarfile
        archive_path = Path(__file__).resolve().parents[1] / 'upstream/archives/vllm-upstream.tar.gz'
        paths = {'vllm/v1/kv_offload/cpu/manager.py': _MANAGER_SHA256,
                 'vllm/v1/kv_offload/cpu/policies/lru.py': _LRU_SHA256,
                 'vllm/v1/kv_offload/cpu/policies/base.py': _CHUNK_SHA256}
        with tarfile.open(archive_path) as archive:
            members = archive.getmembers()
            for path, expected in paths.items():
                member = next(item for item in members if item.name.endswith('/' + path))
                self.assertEqual(hashlib.sha256(archive.extractfile(member).read()).hexdigest(), expected)


if __name__ == '__main__':
    unittest.main()

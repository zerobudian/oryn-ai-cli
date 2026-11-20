"""Bitwise CPU contracts for the opt-in AWQ loader patch; no CUDA validation."""
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

from budian.upstream_patches import apply, manifest

NAME = 'awq-sm89-chunked'
ROOT = Path(__file__).resolve().parents[1]


def definitions(source):
    tree = ast.parse(source)
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def load_function(node, scope):
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<pinned-awq>', 'exec'), scope)
    return scope[node.name]


def converter(source, helper=None):
    scope = {'torch': torch, '_REVERSE_AWQ_PACK_ORDER': [0, 4, 1, 5, 2, 6, 3, 7],
             'PackedvLLMParameter': lambda **kw: SimpleNamespace(data=kw['data']),
             'replace_parameter': lambda layer, name, value: setattr(layer, name, value),
             '_oryn_repack_awq_chunked': helper}
    return load_function(definitions(source)['_convert_awq_to_standard_format'], scope)


class AWQPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = manifest(NAME)
        with tarfile.open(ROOT / 'upstream/archives/vllm-upstream.tar.gz') as archive:
            item = next(item for item in archive if item.name.endswith('/' + cls.spec['path']))
            cls.original = archive.extractfile(item).read()
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.file = cls.root / cls.spec['path']
        cls.file.parent.mkdir(parents=True)
        cls.file.write_bytes(cls.original)
        apply(cls.root, 'apply', NAME)
        cls.patched = cls.file.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_patch_is_hash_bound_reversible_and_rejects_unknown_source(self):
        self.assertEqual(hashlib.sha256(self.patched).hexdigest(), self.spec['patched_sha256'])
        self.assertFalse(apply(self.root, 'apply', NAME)['changed'])
        self.assertTrue(apply(self.root, 'revert', NAME)['changed'])
        self.assertEqual(self.file.read_bytes(), self.original)
        self.assertTrue(apply(self.root, 'apply', NAME)['changed'])
        self.file.write_bytes(self.patched + b'# unknown\n')
        try:
            with self.assertRaisesRegex(ValueError, 'unknown upstream'):
                apply(self.root, 'revert', NAME)
        finally:
            self.file.write_bytes(self.patched)

    def test_chunked_weight_matches_exact_original_packing_on_cpu(self):
        patched = definitions(self.patched.decode())
        repack = load_function(patched['_oryn_repack_awq_chunked'], {'torch': torch})
        original = converter(self.original.decode())
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.long)
        torch.manual_seed(48721)
        for rows, columns in ((8, 1), (24, 3), (2048, 2), (2056, 3)):
            with self.subTest(rows=rows, columns=columns):
                qweight = torch.randint(-(2**31), 2**31, (rows, columns), dtype=torch.int32)
                qzeros = torch.randint(-(2**31), 2**31, (3, columns), dtype=torch.int32)
                layer = SimpleNamespace(qweight=qweight.clone(), qzeros=qzeros.clone())
                original(layer, 'qweight', 'qzeros', 4)
                actual = repack(qweight, 8, shifts, 15, order)
                self.assertTrue(torch.equal(actual, layer.qweight.data))
                self.assertEqual(actual.dtype, torch.int32)
                self.assertTrue(actual.is_contiguous())

    def test_disabled_and_non_cuda_paths_match_original_including_zero_points(self):
        helper = MagicMock(side_effect=AssertionError('experimental helper unexpectedly called'))
        original = converter(self.original.decode())
        patched = converter(self.patched.decode(), helper)
        torch.manual_seed(81)
        weight = torch.randint(-(2**31), 2**31, (24, 5), dtype=torch.int32)
        zeros = torch.randint(-(2**31), 2**31, (7, 5), dtype=torch.int32)
        for env_value in ('0', '1'):
            left = SimpleNamespace(qweight=weight.clone(), qzeros=zeros.clone())
            right = SimpleNamespace(qweight=weight.clone(), qzeros=zeros.clone())
            original(left, 'qweight', 'qzeros', 4)
            with patch.dict(os.environ, {'ORYN_AWQ_CHUNKED_REPACK': env_value}):
                patched(right, 'qweight', 'qzeros', 4)
            self.assertTrue(torch.equal(left.qweight.data, right.qweight.data))
            self.assertTrue(torch.equal(left.qzeros.data, right.qzeros.data))
        helper.assert_not_called()

    def test_guard_requires_explicit_ada_cuda_and_four_bits(self):
        tree = definitions(self.patched.decode())
        text = ast.unparse(tree['_convert_awq_to_standard_format'])
        self.assertIn("os.environ.get('ORYN_AWQ_CHUNKED_REPACK') == '1'", text)
        self.assertIn("device.type == 'cuda'", text)
        self.assertIn("os.environ.get('BUDIAN_RTX_OPTIMIZATION', 'auto') != 'off'", text)
        self.assertIn('torch.cuda.get_device_capability(device) == (8, 9)', text)
        self.assertIn('size_bits == 4', text)

    def test_simulated_sm89_gate_reaches_chunked_code_and_preserves_zero_points(self):
        repack = load_function(definitions(self.patched.decode())['_oryn_repack_awq_chunked'], {'torch': torch})
        helper = MagicMock(wraps=repack)
        patched = converter(self.patched.decode(), helper)
        original = converter(self.original.decode())
        torch.manual_seed(415)
        weight = torch.randint(-(2**31), 2**31, (2056, 3), dtype=torch.int32)
        zeros = torch.randint(-(2**31), 2**31, (5, 3), dtype=torch.int32)
        reference = SimpleNamespace(qweight=weight.clone(), qzeros=zeros.clone())
        original(reference, 'qweight', 'qzeros', 4)
        simulated = SimpleNamespace(qweight=SimpleNamespace(device=torch.device('cuda:0'), data=weight.clone()),
                                    qzeros=zeros.clone())
        real_tensor, real_arange = torch.tensor, torch.arange
        def cpu_tensor(*args, **kwargs):
            kwargs.pop('device', None)
            return real_tensor(*args, **kwargs)
        def cpu_arange(*args, **kwargs):
            kwargs.pop('device', None)
            return real_arange(*args, **kwargs)
        with patch.dict(os.environ, {'ORYN_AWQ_CHUNKED_REPACK': '1', 'BUDIAN_RTX_OPTIMIZATION': 'auto'}), \
             patch.object(torch, 'tensor', side_effect=cpu_tensor), \
             patch.object(torch, 'arange', side_effect=cpu_arange), \
             patch.object(torch.cuda, 'get_device_capability', return_value=(8, 9)):
            patched(simulated, 'qweight', 'qzeros', 4)
        helper.assert_called_once()
        self.assertTrue(torch.equal(reference.qweight.data, simulated.qweight.data))
        self.assertTrue(torch.equal(reference.qzeros.data, simulated.qzeros.data))
        helper.reset_mock()
        disabled = SimpleNamespace(qweight=SimpleNamespace(device=torch.device('cuda:0'), data=weight.clone()),
                                   qzeros=zeros.clone())
        with patch.dict(os.environ, {'ORYN_AWQ_CHUNKED_REPACK': '1', 'BUDIAN_RTX_OPTIMIZATION': 'off'}), \
             patch.object(torch, 'tensor', side_effect=cpu_tensor), \
             patch.object(torch, 'arange', side_effect=cpu_arange), \
             patch.object(torch.cuda, 'get_device_capability', return_value=(8, 9)):
            patched(disabled, 'qweight', 'qzeros', 4)
        helper.assert_not_called()
        self.assertTrue(torch.equal(reference.qweight.data, disabled.qweight.data))
        self.assertTrue(torch.equal(reference.qzeros.data, disabled.qzeros.data))
        non_ada = SimpleNamespace(qweight=SimpleNamespace(device=torch.device('cuda:0'), data=weight.clone()),
                                  qzeros=zeros.clone())
        with patch.dict(os.environ, {'ORYN_AWQ_CHUNKED_REPACK': '1', 'BUDIAN_RTX_OPTIMIZATION': 'auto'}), \
             patch.object(torch, 'tensor', side_effect=cpu_tensor), \
             patch.object(torch, 'arange', side_effect=cpu_arange), \
             patch.object(torch.cuda, 'get_device_capability', return_value=(12, 0)):
            patched(non_ada, 'qweight', 'qzeros', 4)
        helper.assert_not_called()
        self.assertTrue(torch.equal(reference.qweight.data, non_ada.qweight.data))
        self.assertTrue(torch.equal(reference.qzeros.data, non_ada.qzeros.data))

    def test_chunk_allocation_failure_propagates_without_fallback(self):
        repack = load_function(definitions(self.patched.decode())['_oryn_repack_awq_chunked'], {'torch': torch})
        weight = torch.zeros((8, 2), dtype=torch.int32)
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])
        with patch.object(torch, 'empty', side_effect=RuntimeError('synthetic allocation failure')):
            with self.assertRaisesRegex(RuntimeError, 'synthetic allocation failure'):
                repack(weight, 8, shifts, 15, order)

    def test_other_upstream_functions_and_classes_are_unchanged(self):
        def collect(source):
            return {node.name: ast.dump(node) for node in ast.parse(source).body
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                    and node.name not in {'_oryn_repack_awq_chunked', '_convert_awq_to_standard_format'}}
        self.assertEqual(collect(self.original), collect(self.patched))

    def test_unified_patch_matches_manifest_and_reverts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / self.spec['path']
            path.parent.mkdir(parents=True)
            path.write_bytes(self.original)
            patch_file = ROOT / 'upstream/patches/awq-sm89-chunked.patch'
            subprocess.run(['git', 'apply', '--check', str(patch_file)], cwd=root, check=True)
            subprocess.run(['git', 'apply', str(patch_file)], cwd=root, check=True)
            self.assertEqual(path.read_bytes(), self.patched)
            subprocess.run(['git', 'apply', '--reverse', str(patch_file)], cwd=root, check=True)
            self.assertEqual(path.read_bytes(), self.original)


if __name__ == '__main__':
    unittest.main()

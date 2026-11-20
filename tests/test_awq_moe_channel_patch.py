"""CPU allocation contracts for an opt-in AWQ MoE source fix; no CUDA claim."""
import __future__
import ast
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest

import torch

from budian.upstream_patches import apply, manifest


ROOT = Path(__file__).resolve().parents[1]
NAME = 'awq-moe-channel'


def load_create_weights(source):
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'AutoAWQMoEMethod')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'create_weights')
    enum = SimpleNamespace(GROUP=SimpleNamespace(value='group'), CHANNEL=SimpleNamespace(value='channel'))
    def set_weight_attrs(parameter, attrs):
        for name, value in attrs.items():
            setattr(parameter, name, value)
    scope = {'torch': torch, 'Parameter': torch.nn.Parameter, 'FusedMoeWeightScaleSupported': enum,
             'set_weight_attrs': set_weight_attrs}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<pinned-awq-moe>', 'exec',
                 flags=__future__.annotations.compiler_flag), scope)
    return scope['create_weights']


class AWQMoEChannelPatchTests(unittest.TestCase):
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

    def create(self, source, group_size):
        layer = torch.nn.Module()
        method = SimpleNamespace(input_dtype=None, moe=SimpleNamespace(w13_num_shards=2),
                                 quant_config=SimpleNamespace(group_size=group_size, pack_factor=8))
        load_create_weights(source)(method, layer, 2, 128, 128, torch.float16)
        return layer

    def test_channelwise_allocation_reproduces_and_repairs_negative_dimensions(self):
        with self.assertRaisesRegex(RuntimeError, 'negative dimension'):
            self.create(self.original, -1)
        layer = self.create(self.patched, -1)
        self.assertEqual((layer.num_groups_w13, layer.num_groups_w2), (1, 1))
        self.assertEqual(tuple(layer.w13_scales.shape), (2, 1, 256))
        self.assertEqual(tuple(layer.w2_scales.shape), (2, 1, 128))
        self.assertEqual(tuple(layer.w13_qzeros.shape), (2, 1, 32))
        self.assertEqual(tuple(layer.w2_qzeros.shape), (2, 1, 16))
        self.assertEqual(layer.w13_scales.quant_method, 'channel')
        self.assertEqual(layer.w2_scales.quant_method, 'channel')

    def test_groupwise_path_retains_shapes_and_loader_metadata(self):
        old, new = self.create(self.original, 32), self.create(self.patched, 32)
        self.assertEqual((old.num_groups_w13, old.num_groups_w2), (new.num_groups_w13, new.num_groups_w2))
        for name, original in old.named_parameters():
            actual = getattr(new, name)
            self.assertEqual(original.shape, actual.shape)
            self.assertEqual(original.dtype, actual.dtype)
            self.assertEqual(original.quant_method, actual.quant_method)
            self.assertEqual(original.is_transposed, actual.is_transposed)

    def test_hash_gate_revert_and_diff_do_not_overwrite_other_awq_patch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / self.spec['path']
            target.parent.mkdir(parents=True)
            target.write_bytes(self.original)
            patch_file = ROOT / 'upstream/patches/awq-moe-channel.patch'
            subprocess.run(['git', 'apply', '--check', str(patch_file)], cwd=root, check=True)
            subprocess.run(['git', 'apply', str(patch_file)], cwd=root, check=True)
            self.assertEqual(target.read_bytes(), self.patched)
            self.assertEqual(apply(root, 'check', NAME)['state'], 'patched')
            self.assertTrue(apply(root, 'revert', NAME)['changed'])
            self.assertEqual(target.read_bytes(), self.original)
            apply(root, 'apply', 'awq-sm89-chunked')
            with self.assertRaisesRegex(ValueError, 'unknown upstream'):
                apply(root, 'apply', NAME)


if __name__ == '__main__':
    unittest.main()

"""CPU evidence for the pinned offloader's Qwen4-shaped byte registration.

The real upstream registration method is executed with synthetic CPU tensors
and lightweight config/worker doubles. This does not validate CUDA copies,
real model loading, scheduler integration, or QSA's connector support flag.
"""
import ast
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None


@dataclass
class AttentionSpec:
    page_size_bytes: int
    unpadded_page_size_bytes: int


class MambaSpec:
    pass


@dataclass
class CanonicalKVCacheTensor:
    tensor: object
    page_size_bytes: int


@dataclass
class CanonicalKVCacheRef:
    tensor_idx: int
    page_size_bytes: int
    mapping: object = None


@dataclass
class CanonicalKVCaches:
    tensors: list
    group_data_refs: list


@unittest.skipIf(torch is None, 'CPU PyTorch is required')
class Qwen4OffloadLayoutTests(unittest.TestCase):
    def test_pinned_worker_registers_packed_nvfp4_and_indexer_bytes(self):
        root = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/workspace/vllm-current'))
        source = root / 'vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py'
        if not source.is_file():
            if 'VLLM_NEW_SNAPSHOT' in os.environ:
                self.fail(f'pinned source missing: {source}')
            self.skipTest('vLLM source snapshot is unavailable')
        tree = ast.parse(source.read_text())
        worker = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                      and n.name == 'OffloadingConnectorWorker')
        method = next(n for n in worker.body if isinstance(n, ast.FunctionDef)
                      and n.name == 'register_kv_caches')
        scope = {'torch': torch, 'defaultdict': defaultdict, 'AttentionSpec': AttentionSpec,
                 'MambaSpec': MambaSpec, 'CanonicalKVCacheTensor': CanonicalKVCacheTensor,
                 'CanonicalKVCacheRef': CanonicalKVCacheRef, 'CanonicalKVCaches': CanonicalKVCaches,
                 'derive_canonical_mappings': lambda *args: {},
                 'get_offloading_group_ids': lambda cfg: (0, 1),
                 'group_kernel_blocks': lambda tensor, n: tensor if tensor.shape[0] == n
                                          else tensor.unflatten(0, (n, -1))}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)
        # QSA's NVFP4 state is K and V, each with 128 payload bytes and
        # 16 scale bytes, per head/token. The indexer is a separate group.
        qsa = torch.arange(2 * 2 * 16 * 288, dtype=torch.int32).to(torch.uint8).reshape(2, 2, 16, 288)
        index = torch.arange(2 * 1 * 16 * 64, dtype=torch.float32).to(torch.bfloat16).reshape(2, 1, 16, 64)
        groups = [SimpleNamespace(host_resident=False, layer_names=['qsa'],
                                  kv_cache_specs={'qsa': AttentionSpec(2 * 16 * 288, 2 * 16 * 288)}),
                  SimpleNamespace(host_resident=False, layer_names=['index'],
                                  kv_cache_specs={'index': AttentionSpec(16 * 64 * 2, 16 * 64 * 2)})]
        config = SimpleNamespace(kv_cache_groups=groups, num_blocks=2, hisparse_host_num_blocks=None)
        captured = []
        instance = SimpleNamespace(kv_cache_config=config, vllm_config=object(), _init_worker=captured.append)
        scope['register_kv_caches'](instance, {'qsa': qsa, 'index': index})
        result, = captured
        self.assertEqual(len(result.group_data_refs), 2)
        for group_id, source_tensor in enumerate((qsa, index)):
            refs = result.group_data_refs[group_id]
            self.assertEqual(len(refs), 1)
            view = result.tensors[refs[0].tensor_idx].tensor
            self.assertTrue(torch.equal(view.view(torch.uint8), source_tensor.view(torch.uint8).reshape(2, -1)))
            self.assertEqual(refs[0].page_size_bytes, source_tensor[0].numel() * source_tensor.element_size())


if __name__ == '__main__':
    unittest.main()

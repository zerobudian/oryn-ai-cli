"""Version policy fixtures; no CUDA import, driver or model execution."""
import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from budian.config import Config
from budian.cuda_compat import plan, version


class CudaPolicyTests(unittest.TestCase):
    def hardware(self, cuda, cap='12.0'):
        return {'gpus': [{'index': 0, 'uuid': 'GPU-test', 'compute_capability': cap}],
                'cuda_runtime': {'build_cuda': cuda, 'available': True}}

    def test_sm120_supported_range_and_explicit_upper_bound(self):
        for runtime in ('12.8', '12.9', '13.0', '13.0.96'):
            self.assertEqual(plan(Config(), self.hardware(runtime))['problems'], [])
        for runtime in ('12.7', '13.1', '14.0', None, 'unknown'):
            self.assertTrue(plan(Config(), self.hardware(runtime))['problems'])
        self.assertEqual(plan(Config(cuda_runtime_ceiling='12.8'), self.hardware('12.8'))['preferred_runtime'], '12.8')

    def test_explicit_minor_family_override_and_invalid_config(self):
        c = Config(cuda_runtime_ceiling='13.x').validate()
        self.assertFalse(plan(c, self.hardware('13.2'))['problems'])
        self.assertTrue(plan(c, self.hardware('14.0'))['problems'])
        for value in ('13', '', [], True, '13.0 extra', '13.x.y'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(cuda_runtime_ceiling=value).validate()
        with self.assertRaises(ValueError):
            version('13.x')

    def test_other_architecture_and_visible_device_rules_are_preserved(self):
        for cap in ('7.5', '8.9', '9.0', '10.0', '12.1'):
            result = plan(Config(), self.hardware('14.0', cap))
            self.assertFalse(result['applicable'])
            self.assertFalse(result['problems'])
        hardware = self.hardware('14.0')
        hardware['cuda_visible_devices'] = '-1'
        self.assertFalse(plan(Config(), hardware)['applicable'])

    def test_nvcc_release_parsing_and_toolkit_probe(self):
        from budian.cuda_compat import nvcc_release, toolkit
        self.assertEqual(nvcc_release('Cuda compilation tools, release 12.8, V12.8.93'), '12.8')
        self.assertEqual(nvcc_release('release 13.5'), '13.5')
        self.assertIsNone(nvcc_release('no version here'))
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / 'bin' / 'nvcc'
            binary.parent.mkdir()
            binary.write_text('')
            probe = SimpleNamespace(stdout='Cuda compilation tools, release 13.5, V13.5.37')
            result = toolkit({'CUDA_HOME': d, 'PATH': ''}, run=lambda *a, **k: probe)
            self.assertEqual(result, {'nvcc': str(binary), 'release': '13.5'})
        self.assertIsNone(toolkit({'CUDA_HOME': '/nonexistent', 'PATH': '/nonexistent'})['release'])

    def test_nvfp4_sm120_blocks_only_the_observed_jit_trap(self):
        from budian.cuda_compat import native_fp4_readiness
        native, hardware = {'format': 'NVFP4'}, self.hardware('13.0')
        blocked = native_fp4_readiness(native, hardware, {'release': '12.8'}, environment={}, cubin=False, flashinfer=True)
        self.assertEqual(len(blocked['problems']), 1)
        self.assertIn('12.9', blocked['problems'][0])
        self.assertIn('flashinfer-cubin', blocked['problems'][0])
        mitigated = native_fp4_readiness(
            native, hardware, {'release': '12.8'}, attention_backend='TRITON_ATTN',
            environment={'VLLM_DISABLED_KERNELS': 'FlashInferCutlassNvFp4LinearKernel'}, cubin=False,
            flashinfer=True)
        self.assertTrue(mitigated['mitigated'])
        self.assertEqual(mitigated['problems'], [])
        for kit, cubin in (({'release': '12.9'}, False), ({'release': '12.8'}, True),
                           ({'release': None}, False), ({'release': '13.5'}, False)):
            with self.subTest(kit=kit, cubin=cubin):
                result = native_fp4_readiness(native, hardware, kit, environment={}, cubin=cubin, flashinfer=True)
                self.assertTrue(result['mitigated'])
                self.assertEqual(result['problems'], [])
        absent = native_fp4_readiness(native, hardware, {'release': '12.8'}, environment={},
                                      cubin=False, flashinfer=False)
        self.assertTrue(absent['mitigated'])
        self.assertEqual(absent['problems'], [])
        other = native_fp4_readiness(native, self.hardware('13.0', cap='8.9'),
                                     {'release': '12.8'}, environment={}, cubin=False, flashinfer=True)
        self.assertFalse(other['applicable'])
        self.assertEqual(other['problems'], [])

    def test_preflight_blocks_sm120_nvfp4_before_loading_and_honours_the_workaround(self):
        import struct
        from budian.runtime import preflight
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'config.json').write_text(json.dumps({
                'model_type': 'custom_fixture', 'architectures': ['SyntheticFixture'],
                'max_position_embeddings': 131072, 'num_hidden_layers': 2,
                'num_key_value_heads': 2, 'num_attention_heads': 4, 'hidden_size': 16,
                'quantization_config': {
                    'quant_method': 'compressed-tensors', 'format': 'nvfp4-pack-quantized',
                    'config_groups': {'group_0': {'weights': {
                        'type': 'float', 'num_bits': 4, 'strategy': 'tensor_group',
                        'group_size': 16, 'symmetric': True}}}}}))
            name = 'model.layers.0.self_attn.q_proj.weight'
            header = json.dumps({name: {'dtype': 'BF16', 'shape': [2, 2], 'data_offsets': [0, 8]}}).encode()
            (root / 'model.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + b'\0' * 8)
            config = Config(evidence_path=str(root / 'missing.json'))
            config.repository.path = d
            hardware = {'gpus': [{'index': 0, 'name': 'RTX 5090', 'uuid': 'GPU-test',
                                  'compute_capability': '12.0', 'driver': '595',
                                  'total_mib': 32000, 'free_mib': 30000}],
                        'packages': {'vllm': '0.32.0', 'torch': '2.13.0'},
                        'cuda_runtime': {'build_cuda': '13.0', 'available': True},
                        'cuda_visible_devices': None}
            patches = [patch('budian.runtime.detect', return_value=hardware),
                       patch('budian.runtime.toolkit', return_value={'nvcc': '/cuda/bin/nvcc', 'release': '12.8'}),
                       patch('budian.cuda_compat._flashinfer_installed', return_value=True),
                       patch('budian.cuda_compat._cubin_installed', return_value=False)]
            for item in patches:
                item.start()
            try:
                blocked = preflight(config)
                self.assertTrue(any('SM120 NVFP4 with CUDA toolkit 12.8' in p for p in blocked['problems']))
                config.attention_backend = 'TRITON_ATTN'
                with patch.dict('os.environ', {'VLLM_DISABLED_KERNELS': 'FlashInferCutlassNvFp4LinearKernel'}):
                    mitigated = preflight(config)
                self.assertFalse(any('SM120 NVFP4' in p for p in mitigated['problems']))
                self.assertTrue(mitigated['native_fp4']['mitigated'])
            finally:
                for item in patches:
                    item.stop()

    def test_constrained_build_rejects_unsupported_or_mismatched_toolchains_before_build(self):
        from tools.vllm_build import main
        for compiler, runtime in (('13.1', '13.0'), ('13.0', '13.1'), ('13.0', '12.9')):
            with self.subTest(compiler=compiler, runtime=runtime), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                for name in ('CMakeLists.txt', 'pyproject.toml', 'LICENSE'):
                    (root / name).touch()
                output = io.StringIO()
                argv = ['vllm_build', '--source', d, '--cuda-version-ceiling', '13.0', '--execute']
                fake_torch = SimpleNamespace(version=SimpleNamespace(cuda=runtime))
                with patch('sys.argv', argv), patch.dict('sys.modules', {'torch': fake_torch}), \
                     patch('tools.vllm_build.shutil.which', return_value='/synthetic/nvcc'), \
                     patch('tools.vllm_build.subprocess.run', return_value=SimpleNamespace(stdout='release '+compiler)) as run, \
                     contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
                self.assertFalse(json.loads(output.getvalue())['executed'])
                self.assertTrue(all('--version' in c.args[0] for c in run.call_args_list))

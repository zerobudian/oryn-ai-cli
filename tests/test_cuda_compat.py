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

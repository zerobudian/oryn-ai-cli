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

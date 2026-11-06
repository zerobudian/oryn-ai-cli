"""Backend policy fixtures, not Apple hardware/model validation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from budian.apple import memory_plan, preflight
from budian.backends import selected
from budian.config import Config
from budian.runtime import command, process_ticks, status
from test_core import fixture


def apple_config(**kwargs):
    return Config(inference_backend='mlx', max_num_seqs=1, activation_dtype='auto',
                  enable_auto_tool_choice=False, **kwargs)


def hardware():
    return {'system': 'Darwin', 'machine': 'arm64', 'macos': '15.0',
            'packages': {'mlx': 'fixture', 'mlx-lm': 'fixture', 'psutil': 'fixture'},
            'metal': {'available': True, 'api_supported': True, 'model_supported': True,
                      'device': {'memory_size': 32 << 30, 'memory_available': 24 << 30,
                                 'max_recommended_working_set_size': 24 << 30}}}


class ApplePolicyTests(unittest.TestCase):
    def test_selection_preserves_linux_other_architectures_and_explicit_override(self):
        for system, machine, expected in [('Linux','x86_64','vllm'), ('Linux','aarch64','vllm'),
                                          ('Darwin','x86_64','vllm'), ('Darwin','arm64','mlx')]:
            self.assertEqual(selected(Config(), system, machine), expected)
            self.assertEqual(selected(Config(inference_backend='vllm'), system, machine), 'vllm')
        self.assertEqual(command(apple_config(), {}, config_path='/tmp/apple.json'),
                         [__import__('sys').executable, '-m', 'budian.mlx_backend', '--config', '/tmp/apple.json'])

    def test_memory_budget_respects_current_available_ram_and_os_reserve(self):
        device = hardware()['metal']['device']
        self.assertEqual(memory_plan(apple_config(), device)['memory_limit_bytes'], 16 << 30)
        device['memory_available'] = 12 << 30
        self.assertEqual(memory_plan(apple_config(), device)['memory_limit_bytes'], 4 << 30)
        for config in (apple_config(mlx_memory_limit_gib=5), apple_config(host_ram_reserve_gib=32),
                       apple_config(mlx_cache_limit_mib=4096), apple_config(mlx_memory_limit_gib=1e308)):
            with self.assertRaises(ValueError):
                memory_plan(config, device)

    def test_cpu_fixture_preflight_reports_capability_limits_and_unverified_state(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture(Path(directory))
            config = apple_config()
            config.repository.path = directory
            report = preflight(config, hardware=hardware())
            self.assertTrue(report['ready'], report['problems'])
            self.assertEqual(report['verification_status'], 'unverified')
            for name, value in [('mtp_enabled',True), ('vision_enabled',True), ('retention','kv'),
                                ('kv_cache_dtype','fp8'), ('max_num_seqs',4), ('verification_mode','verified')]:
                with self.subTest(name=name):
                    changed = apple_config()
                    changed.repository.path = directory
                    setattr(changed, name, value)
                    self.assertFalse(preflight(changed, hardware=hardware())['ready'])
            unavailable = hardware()
            unavailable.update(system='Linux', machine='x86_64', metal={})
            self.assertFalse(preflight(config, hardware=unavailable)['ready'])

    def test_non_mlx_quantization_is_rejected_without_trying_to_convert(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            config = apple_config()
            config.repository.path = directory
            source = json.loads((root/'config.json').read_text())
            source['quantization_config'] = {'quant_method': 'unavailable_fixture_format'}
            (root/'config.json').write_text(json.dumps(source))
            report = preflight(config, hardware=hardware())
            self.assertTrue(any('separately exported MLX' in p for p in report['problems']))

    def test_darwin_service_identity_detects_pid_reuse_and_zombies(self):
        process = SimpleNamespace(create_time=lambda: 123.456789, status=lambda: 'running')
        sdk = SimpleNamespace(Process=lambda pid: process, STATUS_ZOMBIE='zombie', Error=RuntimeError)
        with patch('budian.runtime.platform.system', return_value='Darwin'), patch.dict('sys.modules', {'psutil': sdk}):
            self.assertEqual(process_ticks(42), '123456789')
            with tempfile.TemporaryDirectory() as directory:
                config = Config(state_dir=directory)
                (Path(directory)/'service.json').write_text(json.dumps({'pid':42,'start_ticks':'123456789'}))
                self.assertTrue(status(config)['running'])
                process.create_time = lambda: 124.
                self.assertFalse(status(config)['running'])
                process.status = lambda: 'zombie'
                self.assertIsNone(process_ticks(42))

    def test_invalid_backend_and_memory_options_do_not_save(self):
        for kwargs in ({'inference_backend':[]}, {'inference_backend':'unknown'}, {'mlx_memory_limit_gib':True},
                       {'mlx_prefill_step_size':0}, {'mlx_cache_limit_mib':-1},
                       {'mtp_nonblocking_confidence_copy':True}, {'mtp_nonblocking_confidence_copy':'yes'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config, NATIVE_CONTEXT_CEILING
from budian.model_profile import TARGET_MODEL
from budian.service_profile import profile

_GATEWAY_IMPORT_ERROR = None
try:  # fastapi/starlette are optional in this environment; keep the API test real when present
    from budian.gateway import create_app
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without the gateway stack
    create_app = None
    _GATEWAY_IMPORT_ERROR = str(exc)


def qwen4_checkpoint_config():
    """Declared Qwen4-35B-A3B config.json facts (docs/qwen4-model-facts.md §3.4)."""
    p = TARGET_MODEL
    linear = p.linear_attention
    text = {
        'model_type': p.text_model_type,
        'hidden_size': p.hidden_size, 'num_hidden_layers': p.num_hidden_layers,
        'num_attention_heads': p.num_attention_heads,
        'num_key_value_heads': p.num_key_value_heads, 'head_dim': p.head_dim,
        'layer_types': list(p.layer_types),
        'max_position_embeddings': p.max_position_embeddings, 'vocab_size': p.vocab_size,
        'num_experts': p.num_experts, 'num_experts_per_tok': p.experts_per_token,
        'moe_intermediate_size': p.moe_intermediate_size,
        'shared_expert_intermediate_size': p.shared_expert_intermediate_size,
        'mtp_num_hidden_layers': p.mtp_layers,
        'mtp': {'hybrid': True, 'num_hidden_layers': 1},
        'linear_num_key_heads': linear['linear_num_key_heads'],
        'linear_key_head_dim': linear['linear_key_head_dim'],
        'linear_num_value_heads': linear['linear_num_value_heads'],
        'linear_value_head_dim': linear['linear_value_head_dim'],
        'linear_conv_kernel_dim': linear['linear_conv_kernel_dim'],
        'mamba_ssm_dtype': linear['mamba_ssm_dtype'],
    }
    return {'architectures': list(p.architectures), 'model_type': p.model_type,
            'text_config': text,
            'vision_config': {'depth': p.vision_layers, 'hidden_size': p.vision_hidden_size,
                              'model_type': 'qwen4_moe_vision'}}


class ServiceProfileTests(unittest.IsolatedAsyncioTestCase):
    def test_context_policy_reports_explicit_native_ceiling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text(json.dumps({'model_type': 'synthetic'}))
            config = Config(max_model_len=NATIVE_CONTEXT_CEILING)
            config.repository.path = directory
            context = profile(config)['context']
            self.assertEqual(context['target_tokens'], NATIVE_CONTEXT_CEILING)
            self.assertEqual(context['policy_ceiling_tokens'], NATIVE_CONTEXT_CEILING)

    @unittest.skipIf(create_app is None, 'gateway stack unavailable: %s' % _GATEWAY_IMPORT_ERROR)
    async def test_startup_summary_and_api_are_content_free_and_not_read_per_request(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, BUDIAN_API_KEY='test-key'):
            root = Path(directory)
            (root / 'config.json').write_text(json.dumps({'model_type': 'synthetic',
                'quantization_config': {'quant_method': 'awq'}}))
            (root / 'chat_template.jinja').write_text('<tool_call><function=calc>')
            (root / 'tokenizer.json').write_text('{}')
            config = Config(state_dir=directory, system_prompt='private prompt')
            config.repository.path = directory
            summary = profile(config)
            self.assertEqual(summary['protocol']['tool_call_parser'], 'qwen3_coder')
            self.assertEqual(summary['warnings'], [])
            self.assertIsNone(summary['model_profile'])
            self.assertIsNone(summary['kv_geometry'])
            self.assertIsNone(summary['engine_defaults'])
            self.assertIsNone(summary['engine_ready'])
            self.assertNotIn('private prompt', json.dumps(summary))
            self.assertNotIn(directory, json.dumps(summary))
            runtime = {'phase': 'ready', 'dashboard': {'phase': 'running'}}
            app = create_app(config, 'backend-key', httpx.MockTransport(lambda r: httpx.Response(200)),
                             service_profile=summary, runtime_status=runtime)
            (root / 'config.json').write_text('{broken')
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
                self.assertEqual((await client.get('/v1/oryn/configuration')).status_code, 401)
                response = await client.get('/v1/oryn/configuration', headers={'Authorization': 'Bearer test-key'})
                self.assertEqual(response.json()['configuration'], summary)
                self.assertNotIn('backend-key', response.text)
                self.assertNotIn('private prompt', response.text)
                runtime['dashboard'] = {'phase': 'unavailable', 'restart_exhausted': True}
                response = await client.get('/v1/oryn/status', headers={'Authorization': 'Bearer test-key'})
                self.assertTrue(response.json()['supervisor']['dashboard']['restart_exhausted'])
                self.assertEqual(response.json()['supervisor']['phase'], 'ready')
                self.assertFalse(list(root.glob('*.jsonl')))


class ModelProfileSummaryTests(unittest.TestCase):
    def _config(self, directory, **overrides):
        config = Config(state_dir=directory)
        config.repository.path = directory
        for key, value in overrides.items():
            setattr(config, key, value)
        return config

    def _qwen4_directory(self, directory):
        root = Path(directory)
        (root / 'config.json').write_text(json.dumps(qwen4_checkpoint_config()))
        (root / 'tokenizer.json').write_text('{}')
        (root / 'chat_template.jinja').write_text('<tool_call><function=calc>')
        return root

    def test_qwen4_summary_declares_profile_geometry_engine_defaults_and_warning(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch('budian.service_profile._vllm_engine_root', return_value=None):
            self._qwen4_directory(directory)
            summary = profile(self._config(directory))
            self.assertIn('engine_does_not_provide_qwen4_support_use_vllm_qwen4_image',
                          summary['warnings'])
            section = summary['model_profile']
            self.assertEqual(section['name'], 'Qwen4-35B-A3B')
            self.assertEqual(section['repo_id'], 'Qwen/Qwen4-35B-A3B')
            self.assertEqual(section['model_type'], 'qwen4_moe')
            self.assertTrue(section['hybrid'])
            self.assertEqual(section['full_attention_layers'], 10)
            self.assertEqual(section['linear_attention_layers'], 30)
            self.assertEqual(section['native_context'], 1048576)
            self.assertTrue(section['moe'])
            self.assertEqual(section['mtp_layers'], 1)
            self.assertTrue(section['vision'])
            self.assertEqual(section['declaration'], 'checkpoint_config')
            geometry = summary['kv_geometry']
            self.assertEqual(geometry['kv_bytes_per_token_per_sequence'], 5689)
            self.assertEqual(geometry['kv_cache_dtype'], 'nvfp4')
            self.assertEqual(geometry['dtype_source'], 'engine_recipe_default')
            defaults = summary['engine_defaults']
            self.assertEqual(defaults['kv_cache_dtype'], 'nvfp4')
            self.assertEqual(defaults['indexer_kv_dtype'], 'fp8')
            self.assertEqual(defaults['gpu_weight_bytes'], 39_700_000_000)
            self.assertEqual(defaults['host_ngram_bytes'], 20_500_000_000)
            self.assertTrue(defaults['required_engine_commit'].startswith('937ab38'))
            ready = summary['engine_ready']
            self.assertFalse(ready['provides_support'])
            self.assertEqual(ready['reason'], 'vllm_not_installed')
            self.assertEqual(ready['required_image'], 'vllm/vllm-openai:qwen4')
            json.dumps(summary)  # API/CLI output must stay JSON serializable
            self.assertNotIn(directory, json.dumps(summary))

    def test_configured_kv_dtype_overrides_the_recipe_geometry(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch('budian.service_profile._vllm_engine_root', return_value=None):
            self._qwen4_directory(directory)
            summary = profile(self._config(directory, kv_cache_dtype='bfloat16'))
            self.assertEqual(summary['kv_geometry']['kv_bytes_per_token_per_sequence'], 20480)
            self.assertEqual(summary['kv_geometry']['kv_cache_dtype'], 'bfloat16')
            self.assertEqual(summary['kv_geometry']['dtype_source'], 'server_config')

    def test_engine_checkout_with_qwen4_markers_clears_the_warning(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as engine:
            self._qwen4_directory(directory)
            registry = Path(engine) / 'model_executor' / 'models' / 'registry.py'
            registry.parent.mkdir(parents=True)
            registry.write_text('"Qwen4MoeForConditionalGeneration": ("vllm.models.qwen4_exp", None),'
                                ' "Qwen4ExpMTP": None, "vllm.models.qwen4_exp"\n')
            (Path(engine) / 'models' / 'qwen4_exp').mkdir(parents=True)
            config = Path(engine) / 'transformers_utils' / 'config.py'
            config.parent.mkdir(parents=True)
            config.write_text('if model_type == "qwen4_moe": pass\n')
            for directory_name, module in (('tool_parsers', 'qwen4_engine_tool_parser'),
                                           ('reasoning', 'qwen4_engine_reasoning_parser')):
                init = Path(engine) / directory_name / '__init__.py'
                init.parent.mkdir(parents=True)
                init.write_text('REGISTRY = {"qwen4": ("%s", None)}\n' % module)
            with patch('budian.service_profile._vllm_engine_root', return_value=Path(engine)), \
                    patch('budian.service_profile._installed_vllm_version', return_value='0.35.0rc1'):
                summary = profile(self._config(directory))
            ready = summary['engine_ready']
            self.assertTrue(ready['provides_support'])
            self.assertTrue(ready['installed'])
            self.assertEqual(ready['installed_version'], '0.35.0rc1')
            self.assertNotIn('engine_does_not_provide_qwen4_support_use_vllm_qwen4_image',
                             summary['warnings'])

    def test_plain_install_without_qwen4_markers_keeps_support_false(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as engine:
            self._qwen4_directory(directory)
            with patch('budian.service_profile._vllm_engine_root', return_value=Path(engine)), \
                    patch('budian.service_profile._installed_vllm_version', return_value='0.34.0'):
                summary = profile(self._config(directory))
            self.assertFalse(summary['engine_ready']['provides_support'])
            self.assertTrue(summary['engine_ready']['installed'])
            self.assertIn('engine_does_not_provide_qwen4_support_use_vllm_qwen4_image',
                          summary['warnings'])


if __name__ == '__main__':
    unittest.main()

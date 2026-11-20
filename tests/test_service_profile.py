import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.gateway import create_app
from budian.service_profile import profile


class ServiceProfileTests(unittest.IsolatedAsyncioTestCase):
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

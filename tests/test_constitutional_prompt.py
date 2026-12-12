import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.constitutional_prompt import DEFAULT_SYSTEM_PROMPT, UTC_SLOT, render_system_prompt
from budian.gateway import create_app


class ConstitutionalPromptTests(unittest.IsolatedAsyncioTestCase):
    def test_literal_prompt_and_optional_timestamp(self):
        self.assertEqual(render_system_prompt(DEFAULT_SYSTEM_PROMPT), '你是 Qwen4-35B-A3B，知识库截止于 2026 年 5 月。')
        self.assertEqual(render_system_prompt(UTC_SLOT, datetime(2026, 11, 15, 5, 18, tzinfo=timezone.utc)),
                         'Current UTC time: 2026-11-15 05:18 UTC')
        with self.assertRaises(ValueError):
            render_system_prompt(UTC_SLOT, datetime(2026, 1, 1))

    async def test_injection_applies_only_to_explicit_oryn_identity(self):
        for identity in ('oryn', 'custom'):
            seen = []
            def backend(request):
                seen.append(json.loads(request.content))
                return httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}, 'finish_reason': 'stop'}]})
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, BUDIAN_API_KEY='test'):
                config = Config(state_dir=directory, adaptive_admission=False, model_identity=identity)
                app = create_app(config, 'private', httpx.MockTransport(backend))
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                             headers={'Authorization': 'Bearer test'}) as client:
                    responses = [
                        await client.post('/v1/chat/completions', json={'messages': [
                            {'role': 'system', 'content': 'client system'}, {'role': 'user', 'content': 'hello'}]}),
                        await client.post('/v1/responses', json={'instructions': 'client instructions', 'input': 'hello'}),
                        await client.post('/v1/completions', json={'prompt': 'raw prompt'}),
                    ]
                self.assertEqual([r.status_code for r in responses], [200, 200, 200])
                prompts = [seen[0]['messages'][0]['content'], seen[1]['messages'][0]['content'], seen[2]['prompt']]
                for prompt in prompts:
                    self.assertEqual(prompt.count(DEFAULT_SYSTEM_PROMPT), int(identity == 'oryn'))
                self.assertTrue(prompts[0].endswith('client system'))
                self.assertTrue(prompts[1].endswith('client instructions'))
                self.assertTrue(prompts[2].endswith('raw prompt'))

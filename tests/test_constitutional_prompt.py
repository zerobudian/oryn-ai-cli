import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.constitutional_prompt import DEFAULT_SYSTEM_PROMPT, UTC_SLOT, render_system_prompt
from budian.gateway import create_app


class ConstitutionalPromptTests(unittest.IsolatedAsyncioTestCase):
    def test_actual_clock_is_utc_when_process_timezone_is_not_utc(self):
        code = '''import time
from datetime import datetime, timezone
from budian.constitutional_prompt import render_system_prompt, UTC_SLOT
time.tzset()
before=time.time()
value=render_system_prompt(UTC_SLOT)
after=time.time()
parsed=datetime.strptime(value, 'Current UTC time: %Y-%m-%d %H:%M UTC').replace(tzinfo=timezone.utc).timestamp()
assert before-60 <= parsed <= after, (before, parsed, after)
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                                env={**os.environ, 'TZ': 'Pacific/Honolulu'}, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_default_template_renders_exact_position_and_aware_utc(self):
        config = Config().validate()
        self.assertTrue(config.system_prompt_enabled)
        self.assertEqual(config.system_prompt, DEFAULT_SYSTEM_PROMPT)
        local = datetime(2026, 11, 15, 13, 18, tzinfo=timezone(timedelta(hours=8)))
        rendered = render_system_prompt(DEFAULT_SYSTEM_PROMPT, local)
        self.assertIn('Current UTC time: 2026-11-15 05:18 UTC', rendered)
        self.assertLess(rendered.index('Otherwise, acknowledge uncertainty'), rendered.index('Current UTC time:'))
        self.assertLess(rendered.index('Current UTC time:'), rendered.index('Oryn Behavioral Constitution'))
        self.assertEqual(rendered.count('Current UTC time:'), 1)
        self.assertNotIn(UTC_SLOT, rendered)
        self.assertNotIn('CODEX_ONLY', rendered)
        self.assertNotIn('@Codex', rendered)
        with self.assertRaises(ValueError):
            render_system_prompt(DEFAULT_SYSTEM_PROMPT, datetime(2026, 1, 1))

    async def test_each_generation_request_gets_a_fresh_utc_timestamp_without_leaking_directives(self):
        seen = []
        def backend(request):
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}, 'finish_reason': 'stop'}]})
        moments = [datetime(2026, 11, 15, 5, minute, tzinfo=timezone.utc) for minute in (18, 19, 20)]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, BUDIAN_API_KEY='test'), \
                patch('budian.constitutional_prompt.datetime') as clock:
            clock.now.side_effect = moments
            config = Config(state_dir=directory, adaptive_admission=False)
            app = create_app(config, 'private', httpx.MockTransport(backend))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                         headers={'Authorization': 'Bearer test'}) as client:
                first = await client.post('/v1/chat/completions', json={'messages': [
                    {'role': 'system', 'content': 'client system'}, {'role': 'user', 'content': UTC_SLOT}]})
                second = await client.post('/v1/responses', json={'instructions': 'client instructions', 'input': 'hello'})
                third = await client.post('/v1/completions', json={'prompt': 'raw prompt'})
            self.assertEqual([first.status_code, second.status_code, third.status_code], [200, 200, 200])
            prompts = [seen[0]['messages'][0]['content'], seen[1]['messages'][0]['content'], seen[2]['prompt']]
            for minute, prompt in zip((18, 19, 20), prompts, strict=True):
                utc_line = f'Current UTC time: 2026-11-15 05:{minute} UTC'
                self.assertIn(utc_line + '\n\nThe current time shown above is provided as a UTC reference only.', prompt)
                self.assertEqual(prompt.count(
                    'Oryn is not aligned with any political ideology, government, or faction. Oryn is aligned with humanity.'
                ), 1)
                self.assertEqual(prompt.count('Current UTC time:'), 1)
                self.assertNotIn('CODEX_ONLY', prompt)
                self.assertNotIn('@Codex', prompt)
                self.assertNotIn(UTC_SLOT, prompt)
            self.assertTrue(prompts[0].endswith('client system'))
            self.assertTrue(prompts[1].endswith('client instructions'))
            self.assertTrue(prompts[2].endswith('raw prompt'))
            self.assertEqual(seen[0]['messages'][1]['content'], UTC_SLOT)
            self.assertEqual(list(Path(directory).iterdir()), [])

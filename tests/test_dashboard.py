import asyncio
import os
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.dashboard import create_app, resources


class DashboardTests(unittest.IsolatedAsyncioTestCase):
    async def test_direct_access_coalesced_samples_and_no_credential_in_assets(self):
        calls = []
        def upstream(request):
            self.assertEqual(request.headers['authorization'], 'Bearer private-test-key')
            calls.append('upstream')
            return httpx.Response(200, json={'active_sequences': 1, 'counts': {'completed': 2}})
        def hardware():
            calls.append('hardware')
            return {'host': {}, 'gpus': [], 'gpu_signal': 'unavailable'}
        with patch.dict(os.environ, BUDIAN_API_KEY='private-test-key'):
            app = create_app(Config(), httpx.MockTransport(upstream), hardware)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
                rows = await asyncio.gather(*(client.get('/api/status') for _ in range(5)))
                self.assertTrue(all(row.json()['service'] == 'available' for row in rows))
                self.assertEqual(calls, ['upstream', 'upstream', 'hardware'])
                for path in ('/', '/assets/app.js', '/assets/style.css'):
                    row = await client.get(path)
                    self.assertEqual(row.status_code, 200)
                    self.assertNotIn('private-test-key', row.text)
                    self.assertNotIn('type="password"', row.text)
                    self.assertEqual(row.headers['cache-control'], 'no-store')
                    self.assertIn("frame-ancestors 'none'", row.headers['content-security-policy'])
                self.assertEqual((await client.get('/assets/unknown')).status_code, 404)

    async def test_backend_unavailable_is_explicit_not_fake_ready(self):
        with patch.dict(os.environ, BUDIAN_API_KEY='key'):
            app = create_app(Config(), httpx.MockTransport(lambda request: httpx.Response(503)),
                             lambda: {'host': {}, 'gpus': [], 'gpu_signal': 'unavailable'})
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
                row = await client.get('/api/status', headers={'Authorization': 'Bearer key'})
                self.assertEqual(row.json()['service'], 'unavailable')
                self.assertIsNone(row.json()['admission'])

    def test_missing_gpu_values_remain_unknown(self):
        with patch('budian.dashboard.subprocess.run') as probe:
            probe.return_value.stdout = '0, Synthetic GPU, [N/A], 49152, 0, [N/A]\n'
            row = resources()['gpus'][0]
            self.assertIsNone(row['memory_used_mib'])
            self.assertIsNone(row['power_watts'])
            self.assertEqual(row['memory_total_mib'], 49152)
        for value in (True, 0, 65536, 6006, 8001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(dashboard_port=value).validate()
        Config(dashboard_port=None).validate()

import asyncio
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config, NATIVE_CONTEXT_CEILING
from budian.dashboard import ResourceSummary, create_app, last_interruption, resources, supervisor_state, public_configuration


class DashboardTests(unittest.IsolatedAsyncioTestCase):
    def test_native_context_limit_is_visible_in_supervisor_status(self):
        import json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(state_dir=directory)
            (root / 'health.json').write_text(json.dumps({'phase': 'loading', 'context': {
                'target_tokens': NATIVE_CONTEXT_CEILING,
                'effective_tokens': NATIVE_CONTEXT_CEILING}}))
            self.assertEqual(supervisor_state(config)['context'], {
                'target_tokens': NATIVE_CONTEXT_CEILING,
                'effective_tokens': NATIVE_CONTEXT_CEILING})

    async def test_independent_monitor_reads_key_created_after_startup(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            config=Config(state_dir=directory)
            def upstream(request):
                self.assertEqual(request.headers['authorization'],'Bearer generated-later')
                return httpx.Response(200,json={})
            app=create_app(config,httpx.MockTransport(upstream),lambda:{'host':{},'gpus':[]})
            async with app.router.lifespan_context(app):
                key=Path(directory)/'api-key';key.write_text('generated-later\n');key.chmod(0o600)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app),base_url='http://test') as client:
                    response=await client.get('/api/status')
                    self.assertEqual(response.json()['service'],'available')
                    self.assertNotIn('generated-later',response.text)

    def test_lifecycle_diagnostics_only_expose_known_operational_fields(self):
        import json
        from pathlib import Path
        from budian.runtime import process_ticks
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'service.json').write_text(json.dumps({'pid': os.getpid(), 'start_ticks': process_ticks(os.getpid())}))
            config = Config(state_dir=directory)
            (root / 'health.json').write_text(json.dumps({'phase': 'recovering', 'reason': 'backend_exited',
                'restart_attempt': 2, 'restart_limit': 3, 'retry_delay_seconds': 2,
                'context': {'target_tokens': 270336, 'effective_tokens': 96000, 'messages': 'private',
                            'backend_error': 'ValueError: adapter failed',
                            'backend_error_log': str(root / 'backend-error.log'),
                            'oversized_error': 'x' * 600},
                'api_key': 'private-key', 'request': 'private-request'}))
            result = supervisor_state(config)
            self.assertEqual(result['phase'], 'recovering')
            self.assertEqual(result['restart_attempt'], 2)
            self.assertEqual(result['context']['effective_tokens'], 96000)
            self.assertEqual(result['context']['backend_error'], 'ValueError: adapter failed')
            self.assertTrue(result['context']['backend_error_log'].endswith('backend-error.log'))
            self.assertNotIn('oversized_error', result['context'])
            self.assertNotIn('private', json.dumps(result))
            (root / 'service.json').unlink()
            self.assertEqual(supervisor_state(config)['phase'], 'exited')
            value = public_configuration({'backend': 'vllm', 'model_type': '/private/local-path',
                                          'system_prompt_enabled': False, 'system_prompt': 'private',
                                          'sampling': {'temperature': .6, 'messages': 'private'}})
            self.assertEqual(value['backend'], 'vllm')
            self.assertNotIn('private', json.dumps(value))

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
                self.assertEqual(calls, ['hardware', 'upstream', 'upstream'])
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
            probe.return_value.stdout = '0, Synthetic GPU, 3, 2, 101, 250\n'
            row = resources()['gpus'][0]
            self.assertIsNone(row['memory_used_mib'])
            self.assertIsNone(row['utilization_percent'])
            self.assertEqual(row['power_watts'], 250)
        for value in (True, 0, 65536, 6006, 8001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(dashboard_port=value).validate()
        Config(dashboard_port=None).validate()

    def test_summary_keeps_missing_values_unknown(self):
        summary = ResourceSummary()
        summary.add({'host': {'memory_total_bytes': 100, 'memory_available_bytes': 40, 'cpu_jiffies': [100, 30]},
                     'gpus': [{'index': 0, 'power_watts': 100, 'memory_used_mib': 10}]})
        summary.add({'host': {'cpu_jiffies': [200, 70]}, 'gpus': [None, {'index': 0, 'power_watts': 200, 'memory_used_mib': None}]})
        metrics = summary.snapshot()['metrics']
        self.assertEqual(metrics['gpu_0_power_watts'], {'samples': 2, 'mean': 150, 'peak': 200})
        self.assertEqual(metrics['gpu_0_memory_used_mib']['samples'], 1)
        self.assertEqual(metrics['host_memory_used_bytes']['mean'], 60)
        self.assertEqual(metrics['host_cpu_utilization_percent']['mean'], 60)
        self.assertNotIn('gpu_0_utilization_percent', metrics)

    def test_malformed_and_extreme_samples_do_not_corrupt_summary(self):
        summary = ResourceSummary()
        summary.add({'host': {'cpu_jiffies': [10**400, 1]},
                     'gpus': [{'index': 0, 'memory_used_mib': 3, 'memory_total_mib': 2,
                               'utilization_percent': 101, 'power_watts': 1e308}]})
        summary.add({'host': {'cpu_jiffies': [100, 20]},
                     'gpus': [{'index': 0, 'power_watts': 1e308}]})
        metrics = summary.snapshot()['metrics']
        self.assertEqual(metrics['gpu_0_power_watts']['mean'], 1e308)
        self.assertNotIn('gpu_0_memory_used_mib', metrics)
        self.assertNotIn('gpu_0_utilization_percent', metrics)
        self.assertNotIn('host_cpu_utilization_percent', metrics)

    async def test_sampling_and_content_free_logging_without_a_viewer(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(state_dir=directory, performance_log_interval_seconds=0.01)
            app = create_app(config, httpx.MockTransport(lambda request: httpx.Response(503)),
                             lambda: {'host': {'memory_total_bytes': 100, 'memory_available_bytes': 30},
                                      'gpus': [], 'gpu_signal': 'unavailable'})
            async with app.router.lifespan_context(app):
                await asyncio.sleep(2.15)
            from pathlib import Path
            import json
            records = [json.loads(line) for line in (Path(directory) / 'resource-performance.jsonl').read_text().splitlines()]
            self.assertEqual(records[0]['metrics']['host_memory_used_bytes']['mean'], 70)
            self.assertGreaterEqual(records[0]['samples'], 2)
            self.assertNotIn('messages', str(records))

    def test_interruption_reader_only_returns_known_content_free_fields(self):
        from pathlib import Path
        import json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last-interruption.json'
            self.assertIsNone(last_interruption(directory))
            path.write_text(json.dumps({'kind': 'backend_exited', 'exit_code': 17, 'time_unix': 123,
                                        'restart_attempt': 1, 'request': 'private'}))
            result = last_interruption(directory)
            self.assertEqual(result['exit_code'], 17)
            self.assertNotIn('request', result)
            path.write_text(json.dumps({'kind': 'gateway_exited', 'exit_code': None, 'time_unix': 123,
                                        'restart_attempt': 1, 'request': 'private'}))
            result = last_interruption(directory)
            self.assertEqual(result['kind'], 'gateway_exited')
            self.assertIsNone(result['exit_code'])
            self.assertNotIn('request', result)
            path.write_text(json.dumps({'kind': 'gateway_exited', 'exit_code': 17, 'time_unix': 123,
                                        'restart_attempt': 1}))
            self.assertIsNone(last_interruption(directory))
            path.write_text('{broken')
            self.assertIsNone(last_interruption(directory))
            path.write_text(json.dumps({'kind': 'backend_exited', 'exit_code': 17, 'time_unix': 10**400,
                                        'restart_attempt': 1}))
            self.assertIsNone(last_interruption(directory))

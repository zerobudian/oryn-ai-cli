import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from budian.performance import PerformanceStats, usage_counts, append_snapshot
from budian.config import Config
from budian.gateway import create_app
from budian.request_budget import StreamTiming


class PerformanceTests(unittest.TestCase):
    def test_private_bounded_logs_and_symlink_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'performance.jsonl'
            target = Path(directory) / 'unrelated'
            target.write_text('unchanged')
            path.symlink_to(target)
            with self.assertRaises(OSError):
                append_snapshot(directory, {'output_tokens': 1}, 40)
            self.assertEqual(target.read_text(), 'unchanged')
            path.unlink()
            for index in range(5):
                append_snapshot(directory, {'output_tokens': index}, 40)
            self.assertLessEqual(path.stat().st_size, 40)
            self.assertLessEqual((Path(directory) / 'performance.jsonl.1').stat().st_size, 40)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
    def test_bounded_quantiles_exact_aggregates_and_missing_usage(self):
        stats = PerformanceStats(0, window=2)
        for ttft in (1., 2., 3.):
            stats.record('completed', 4., ttft, (10, 8))
        stats.record('failed', .1, .1, (999, 999))
        stats.record('completed', 1.)
        row = stats.snapshot(10)
        self.assertEqual(row['input_tokens'], 30)
        self.assertEqual(row['output_tokens'], 24)
        self.assertEqual(row['ttft_mean_seconds'], 2)
        self.assertEqual(row['ttft_p50_seconds'], 2.5)
        self.assertEqual(row['fastest_ttft_seconds'], 1)
        self.assertEqual(row['output_tokens_per_second'], 2.4)
        self.assertEqual(row['counts']['completed_without_usage'], 1)
        self.assertEqual(len(stats.ttfts), 2)

    def test_backend_usage_is_validated_and_stream_usage_is_not_summed_twice(self):
        for invalid in (None, [], {}, {'prompt_tokens':True,'completion_tokens':2},
                        {'prompt_tokens':1,'completion_tokens':-1},
                        {'prompt_tokens':1,'completion_tokens':float('inf')}):
            self.assertIsNone(usage_counts(invalid))
        timing = StreamTiming()
        packet = b'data: {"usage":{"prompt_tokens":10,"completion_tokens":8},"choices":[]}\n\n'
        for chunk in (packet[:13],packet[13:],packet):
            timing.feed(chunk)
        self.assertEqual(timing.usage,(10,8))
        self.assertFalse(timing.first_seen)


class GatewayPerformanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_zdr_lifespan_flushes_only_aggregate_statistics(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,BUDIAN_API_KEY='key'), patch('budian.gateway.runtime_pressure',return_value=False):
            config = Config(state_dir=directory, adaptive_admission=False)
            app = create_app(config,'backend',httpx.MockTransport(lambda request:httpx.Response(200,json={
                'choices':[{'message':{'content':'private-generated-content'}}],
                'usage':{'prompt_tokens':5,'completion_tokens':3}})))
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app),base_url='http://test',headers={'Authorization':'Bearer key'}) as client:
                    result = await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'private-input-content'}]})
                    self.assertEqual(result.status_code,200)
            logged = (Path(directory)/'performance.jsonl').read_text()
            self.assertEqual(json.loads(logged)['output_tokens'],3)
            self.assertNotIn('private',logged)
            self.assertFalse((Path(directory)/'requests.jsonl').exists())
    async def test_usage_counts_and_stream_ttft_are_content_free_in_zdr(self):
        async def backend(request):
            body = json.loads(request.content)
            if body.get('stream'):
                return httpx.Response(200, content=(
                    b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
                    b'data: {"choices":[{"index":0,"delta":{"content":"private-output"}}]}\n\n'
                    b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                    b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\n'
                    b'data: [DONE]\n\n'), headers={'Content-Type':'text/event-stream'})
            return httpx.Response(200,json={'choices':[{'message':{'content':'private-output'}}],
                                           'usage':{'prompt_tokens':5,'completion_tokens':3}})
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,BUDIAN_API_KEY='key'):
            app = create_app(Config(state_dir=directory,adaptive_admission=False), 'backend',httpx.MockTransport(backend))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app),base_url='http://test',headers={'Authorization':'Bearer key'}) as client:
                for stream in (False,True):
                    row = await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'private-input'}], 'stream':stream})
                    self.assertEqual(row.status_code,200)
                rejected = await client.post('/v1/chat/completions', json={}, headers={'Authorization':'Bearer wrong'})
                self.assertEqual(rejected.status_code,401)
                response = await client.get('/v1/oryn/status')
                stats = response.json()['performance']
                self.assertEqual(stats['counts']['completed'],2)
                self.assertEqual(stats['counts']['received_requests'],3)
                self.assertEqual(stats['input_tokens'],10)
                self.assertEqual(stats['output_tokens'],6)
                self.assertEqual(stats['ttft_sample_count'],1)
                self.assertNotIn('private-input', response.text)
                self.assertNotIn('private-output', response.text)
                self.assertEqual(list(Path(directory).iterdir()),[])

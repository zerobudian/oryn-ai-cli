import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from budian.performance import MTPAcceptance, NativeThroughput, PerformanceStats, engine_token_counters, spec_decode_counters, usage_counts, append_snapshot
from budian.config import Config
from budian.gateway import create_app
from budian.request_budget import StreamTiming
from budian.metric_labels import engine_index


class SpecDecodeTests(unittest.TestCase):
    def spec_sample(self, engine, draft, accepted):
        return (f'vllm:spec_decode_num_draft_tokens_total{{engine="{engine}",model_name="oryn"}} {draft}\n'
                f'vllm:spec_decode_num_accepted_tokens_total{{engine="{engine}",model_name="oryn"}} {accepted}\n')

    def test_parser_matches_the_recorded_gpu_run_and_rejects_ambiguity(self):
        # Values captured from the real Ada 32GB run: 783 drafts, 581 accepted.
        counters = spec_decode_counters(self.spec_sample(0, 783, 581))
        self.assertEqual(counters, (783.0, 581.0, 0))
        self.assertEqual(spec_decode_counters('nothing here'), None)
        # accepted > draft is a tracker-level invalid counter, not a parse error
        self.assertEqual(spec_decode_counters(self.spec_sample(0, 10, 11)), (10.0, 11.0, 0))
        self.assertEqual(spec_decode_counters(self.spec_sample(0, 1, 1) + self.spec_sample(1, 2, 2)), None)
        self.assertEqual(spec_decode_counters(self.spec_sample(0, 1, 1) +
                        'vllm:spec_decode_num_draft_tokens_total{engine="1"} 2\n'), None)

    def test_accepted_above_draft_is_reported_as_invalid_counters(self):
        tracker = MTPAcceptance()
        tracker.observe(self.spec_sample(0, 10, 11), 0)
        self.assertEqual(tracker.snapshot(0)['status'], 'invalid_counters')
        self.assertIsNone(tracker.snapshot(0)['cumulative'])

    def test_windows_and_cumulative_acceptance_follow_the_counters(self):
        tracker = MTPAcceptance()
        tracker.observe(self.spec_sample(0, 100, 50), 0)
        self.assertEqual(tracker.snapshot(0)['status'], 'baseline')
        tracker.observe(self.spec_sample(0, 200, 150), 10)
        current = tracker.snapshot(10)['current']
        self.assertEqual(current['draft_tokens'], 100)
        self.assertEqual(current['accepted_tokens'], 100)
        self.assertEqual(current['acceptance_ratio'], 1.0)
        cumulative = tracker.snapshot(10)['cumulative']
        self.assertEqual(cumulative['draft_tokens'], 200)
        self.assertEqual(cumulative['acceptance_ratio'], 0.75)

    def test_missing_counters_invalid_deltas_and_staleness_are_reported(self):
        tracker = MTPAcceptance(stale_after=5)
        tracker.observe('no metrics', 0)
        self.assertEqual(tracker.snapshot(0)['status'], 'missing_or_ambiguous_counters')
        tracker.observe(self.spec_sample(0, 100, 100), 0)
        tracker.observe(self.spec_sample(0, 50, 20), 10)  # counter reset
        self.assertEqual(tracker.snapshot(10)['status'], 'counter_reset')
        tracker.observe(self.spec_sample(0, 100, 100), 20)
        tracker.observe(self.spec_sample(0, 100, 100), 30)  # no drafts in window
        self.assertEqual(tracker.snapshot(30)['status'], 'no_drafts_in_window')
        tracker.observe(self.spec_sample(0, 200, 180), 40)
        self.assertEqual(tracker.snapshot(50)['status'], 'stale')

    def test_performance_snapshot_exposes_the_acceptance_section(self):
        stats = PerformanceStats(0)
        section = stats.snapshot(1)['mtp_acceptance']
        self.assertEqual(section['status'], 'awaiting_counters')
        self.assertIsNone(section['cumulative'])
        self.assertIn('speculative decoding', section['scope'])


class PerformanceTests(unittest.TestCase):
    def test_engine_labels_are_validated_without_extracting_model_content(self):
        self.assertEqual(engine_index('{model_name="x,engine=\\"3\\"",engine="12"}'), 12)
        self.assertEqual(engine_index('{engine="0",model_name="x"}'), 0)
        for labels in ('', '{model_name="x"}', '{engine="-1"}', '{engine="1",engine="2"}',
                       '{engine="1",}', '{engine="1" garbage}', '{model_name="x,engine=\\"3\\""}'):
            self.assertIsNone(engine_index(labels))

    def test_native_engine_change_restarts_baseline(self):
        def sample(engine, prompt, generation):
            return (f'vllm:prompt_tokens_total{{engine="{engine}"}} {prompt}\n'
                    f'vllm:generation_tokens_total{{engine="{engine}"}} {generation}\n')
        tracker = NativeThroughput()
        tracker.observe(sample(0, 10, 10), 0)
        tracker.observe(sample(0, 20, 20), 1)
        tracker.observe(sample(1, 1000, 1000), 2)
        self.assertEqual(tracker.snapshot(2)['status'], 'baseline')
        self.assertIsNone(tracker.snapshot(2)['current'])
        tracker.observe(sample(1, 1010, 1010), 3)
        self.assertEqual(tracker.snapshot(3)['current']['total_tokens_per_second'], 20)

    def test_native_counter_windows_reset_staleness_and_ambiguous_series(self):
        def sample(prompt, generated):
            return (f'vllm:prompt_tokens_total{{model_name="private-model",engine="0"}} {prompt}\n'
                    f'vllm:generation_tokens_total{{model_name="private-model",engine="0"}} {generated}\n')
        tracker = NativeThroughput()
        tracker.observe(sample(100, 20), 0)
        self.assertIsNone(tracker.snapshot(0)['peak'])
        tracker.observe(sample(150, 40), 5)
        row = tracker.snapshot(5)
        self.assertEqual(row['current']['total_tokens_per_second'], 14)
        self.assertEqual(row['peak']['generation_tokens_per_second'], 4)
        self.assertNotIn('private-model', str(row))
        self.assertEqual(tracker.snapshot(21)['status'], 'stale')
        tracker.observe(sample(2, 1), 22)
        self.assertEqual(tracker.snapshot(22)['status'], 'counter_reset')
        tracker.observe(sample(12, 6), 27)
        self.assertEqual(tracker.snapshot(27)['peak']['total_tokens_per_second'], 14)
        tracker.observe(sample(13, 7) + 'vllm:prompt_tokens_total{engine="1"} 2\n', 28)
        self.assertEqual(tracker.snapshot(28)['status'], 'missing_or_ambiguous_counters')
        tracker.observe(sample(100, 50), 29)
        self.assertEqual(tracker.snapshot(29)['status'], 'baseline')
        tracker.observe(sample(110, 55), 100)
        self.assertEqual(tracker.snapshot(100)['status'], 'invalid_or_stale_interval')
        tracker.unavailable()
        self.assertEqual(tracker.snapshot(100)['status'], 'metrics_unavailable')
        self.assertIsNone(tracker.snapshot(100)['current'])
        self.assertEqual(tracker.snapshot(100)['peak']['total_tokens_per_second'], 14)

    def test_native_counter_parser_rejects_invalid_or_missing_values(self):
        for text in ('', 'vllm:prompt_tokens_total 1\n',
                     'vllm:prompt_tokens_total NaN\nvllm:generation_tokens_total 1\n',
                     'vllm:prompt_tokens_total -1\nvllm:generation_tokens_total 1\n',
                     'vllm:prompt_tokens_total 1e100\nvllm:generation_tokens_total 1\n',
                     'vllm:prompt_tokens_total{engine="0"} 1\nvllm:generation_tokens_total{engine="1"} 1\n'):
            self.assertIsNone(engine_token_counters(text))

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
    async def test_background_scrape_exposes_content_free_sampled_peak(self):
        calls = 0
        def backend(request):
            nonlocal calls
            if request.url.path == '/metrics':
                calls += 1
                return httpx.Response(200, text=(
                    f'vllm:prompt_tokens_total{{model_name="private-model",engine="0"}} {calls * 10}\n'
                    f'vllm:generation_tokens_total{{model_name="private-model",engine="0"}} {calls * 5}\n'
                    f'vllm:spec_decode_num_draft_tokens_total{{model_name="private-model",engine="0"}} {calls * 10}\n'
                    f'vllm:spec_decode_num_accepted_tokens_total{{model_name="private-model",engine="0"}} {calls * 6}\n'))
            return httpx.Response(200, json={'success': True})
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, BUDIAN_API_KEY='key'):
            config = Config(state_dir=directory, adaptive_admission=False, kv_retention_enabled=False,
                            cache_ttl_seconds=1, performance_log_interval_seconds=0)
            app = create_app(config, 'backend', httpx.MockTransport(backend))
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test',
                                             headers={'Authorization': 'Bearer key'}) as client:
                    async with asyncio.timeout(10):
                        while True:
                            row = await client.get('/v1/oryn/status')
                            native = row.json()['performance']['native_engine_throughput']
                            if native['peak'] is not None:
                                break
                            await asyncio.sleep(.05)
                    self.assertGreater(native['peak']['total_tokens_per_second'], 0)
                    self.assertEqual(native['windows'], 1)
                    self.assertEqual(row.json()['mtp']['acceptance_ratio'], .6)
                    self.assertNotIn('private-model', row.text)
                    metrics = await client.get('/metrics')
                    self.assertIn('oryn_engine_observed_peak_total_tokens_per_second', metrics.text)
                    self.assertNotIn('private-model', metrics.text)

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

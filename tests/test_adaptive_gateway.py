import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from starlette.requests import ClientDisconnect

import httpx

from budian.config import CONTEXT_LIMIT, Config
from budian.gateway import create_app, ManagedStreamingResponse


class AdaptiveGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.env = patch.dict(os.environ, BUDIAN_API_KEY='test-key')
        self.env.start()
        self.temp = tempfile.TemporaryDirectory()
        self.config = Config(max_num_seqs=1, max_model_len=128, max_output_tokens=16, system_prompt_enabled=False,
                             admission_queue_timeout_seconds=.1, state_dir=self.temp.name)
        self.clients = []
        self.seen = []

    async def asyncTearDown(self):
        for client in self.clients:
            await client.aclose()
        self.temp.cleanup()
        self.env.stop()

    def client(self, generation=None, count=5, limit=None):
        async def backend(request):
            self.seen.append((request.url.path, json.loads(request.content) if request.content else None))
            if request.url.path == '/tokenize':
                return httpx.Response(200, json={'count': count, 'max_model_len': limit or self.config.max_model_len})
            if request.url.path.startswith('/reset_'):
                return httpx.Response(200, json={'success': True})
            if generation:
                return await generation(request)
            return httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}}]})
        self.app = create_app(self.config, 'private', httpx.MockTransport(backend))
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url='http://test',
                                   headers={'Authorization': 'Bearer test-key'})
        self.clients.append(client)
        return client

    async def post(self, client, **kw):
        return await client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'secret'}], **kw})

    async def test_valid_queued_request_completes_after_reservation_release(self):
        entered, unblock = asyncio.Event(), asyncio.Event()
        async def generation(request):
            entered.set()
            await unblock.wait()
            return httpx.Response(200, json={'choices': []})
        c = self.client(generation)
        first = asyncio.create_task(self.post(c))
        await entered.wait()
        second = asyncio.create_task(self.post(c))
        await asyncio.sleep(.02)
        status = (await c.get('/v1/oryn/status')).json()
        self.assertEqual(status['active_sequences'], 1)
        self.assertEqual(status['reserved_tokens'], 21)
        self.assertEqual(status['waiting_requests'], 1)
        unblock.set()
        self.assertEqual([r.status_code for r in await asyncio.gather(first, second)], [200, 200])
        status = (await c.get('/v1/oryn/status')).json()
        self.assertEqual(status['reserved_tokens'], 0)
        self.assertEqual(status['counts']['completed'], 2)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])
        self.assertNotIn('secret', json.dumps(status))

    async def test_burst_drains_after_queued_cancellation(self):
        self.config.admission_queue_timeout_seconds = 5
        unblock = asyncio.Event()

        async def generation(request):
            await unblock.wait()
            return httpx.Response(200, json={'choices': []})

        client = self.client(generation)
        tasks = [asyncio.create_task(self.post(client)) for _ in range(12)]
        try:
            async with asyncio.timeout(3):
                while len(self.app.state.admission.waiting) != 11:
                    await asyncio.sleep(.005)
            tasks[-1].cancel()
            await asyncio.gather(tasks[-1], return_exceptions=True)
        finally:
            unblock.set()
        responses = await asyncio.gather(*tasks[:-1])
        self.assertEqual([r.status_code for r in responses], [200] * 11)
        self.assertFalse(self.app.state.admission.waiting)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_queue_full_timeout_and_cancel_all_release_waiters(self):
        self.config.admission_queue_size = 1
        entered, unblock = asyncio.Event(), asyncio.Event()
        async def generation(request):
            entered.set()
            await unblock.wait()
            return httpx.Response(200, json={})
        c = self.client(generation)
        first = asyncio.create_task(self.post(c))
        await entered.wait()
        queued = asyncio.create_task(self.post(c))
        await asyncio.sleep(.02)
        rejected = await self.post(c)
        self.assertEqual(rejected.status_code, 429)
        self.assertEqual(rejected.json()['error']['code'], 'ingress_capacity')
        self.assertIn('Retry-After', rejected.headers)
        timeout = await queued
        self.assertEqual(timeout.json()['error']['code'], 'admission_queue_timeout')
        cancelled = asyncio.create_task(self.post(c))
        await asyncio.sleep(.02)
        cancelled.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await cancelled
        self.assertEqual(self.app.state.admission.waiting, [])
        unblock.set()
        self.assertEqual((await first).status_code, 200)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_exact_context_limit_includes_output_and_defaults_only_can_shrink(self):
        c = self.client(count=120)
        bad = await self.post(c, max_tokens=9)
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()['error']['code'], 'context_length_exceeded')
        good = await self.post(c, max_tokens=8)
        self.assertEqual(good.status_code, 200)
        self.assertEqual(self.seen[-1][1]['max_tokens'], 8)
        good = await self.post(c)
        self.assertEqual(good.status_code, 200)
        self.assertEqual(self.seen[-1][1]['max_tokens'], 8)
        self.assertEqual(good.headers['x-oryn-token-budget'], 'exact')

    async def test_exact_token_budget_accepts_through_264k_and_rejects_overflow(self):
        self.config.max_model_len = CONTEXT_LIMIT
        self.config.admission_token_counting = 'exact'
        client = self.client(count=CONTEXT_LIMIT - 8)
        within = await self.post(client, max_tokens=8)
        self.assertEqual(within.status_code, 200)
        beyond = await self.post(client, max_tokens=9)
        self.assertEqual(beyond.status_code, 400)
        self.assertEqual(beyond.json()['error']['code'], 'context_length_exceeded')

    async def test_backend_limit_is_authoritative_and_images_skip_tokenize(self):
        c = self.client(count=50, limit=64)
        self.assertEqual((await self.post(c, max_tokens=15)).status_code, 400)
        self.config.vision_enabled = True
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}
        self.seen.clear()
        r = await c.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': [image]}]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers['x-oryn-token-budget'], 'estimated')
        self.assertNotIn('/tokenize', [path for path, _ in self.seen])

    async def test_preprocessor_capacity_and_cancellation_are_bounded(self):
        self.config.admission_queue_size = 0
        entered, unblock = asyncio.Event(), asyncio.Event()
        async def handler(request):
            if request.url.path == '/tokenize':
                entered.set()
                await unblock.wait()
                return httpx.Response(200, json={'count': 1, 'max_model_len': 128})
            return httpx.Response(200, json={})
        app = create_app(self.config, 'private', httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://t',
                                     headers={'Authorization': 'Bearer test-key'}) as c:
            task = asyncio.create_task(self.post(c))
            await entered.wait()
            response = await self.post(c)
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.json()['error']['code'], 'ingress_capacity')
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual((await c.get('/v1/oryn/status')).json()['preparing_requests'], 0)

    async def test_backend_failure_is_not_overload_and_retry_hint_adapts(self):
        async def failure(request):
            return httpx.Response(500, json={'error': 'synthetic device failure'})
        c = self.client(failure)
        self.assertEqual((await self.post(c)).status_code, 502)
        a = self.app.state.admission
        self.assertEqual(a.reserved_tokens, 0)
        self.assertEqual(a.counts['failed'], 1)
        a.service_ewma = 7
        async def overloaded(request):
            return httpx.Response(429)
        c = self.client(overloaded)
        self.app.state.admission.service_ewma = 7
        r = await self.post(c)
        self.assertEqual(r.status_code, 429)
        self.assertEqual(r.headers['retry-after'], '7')

    async def test_hung_backend_has_total_deadline_and_releases_logical_reservation(self):
        self.config.request_timeout_seconds = 1
        async def hung(request):
            await asyncio.Event().wait()
        c = self.client(hung)
        r = await asyncio.wait_for(self.post(c), 2)
        self.assertEqual(r.status_code, 504)
        self.assertEqual(self.app.state.admission.active, 0)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_status_metrics_require_auth_and_omit_payloads(self):
        c = self.client()
        self.assertEqual((await c.get('/metrics', headers={'Authorization': 'Bearer bad'})).status_code, 401)
        await self.post(c)
        r = await c.get('/metrics')
        self.assertIn('oryn_active_sequences 0', r.text)
        self.assertNotIn('secret', r.text)

    async def test_stream_protocol_error_is_not_counted_as_success(self):
        async def generation(request):
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n'
                                  b'data: {"error":{"code":"500"}}\n\ndata: [DONE]\n\n',
                                  headers={'content-type': 'text/event-stream'})
        c = self.client(generation)
        r = await self.post(c, stream=True)
        self.assertIn('"error"', r.text)
        self.assertEqual(self.app.state.admission.counts['failed'], 1)
        self.assertEqual(self.app.state.admission.active, 0)

    async def test_finish_after_done_cannot_validate_an_incomplete_stream(self):
        async def generation(request):
            return httpx.Response(200, content=b'data: [DONE]\n\n'
                                  b'data: {"choices":[{"finish_reason":"stop"}]}\n\n')
        response = await self.post(self.client(generation), stream=True)
        self.assertIn('ended without a terminal result', response.text)
        self.assertNotIn('finish_reason', response.text)
        self.assertEqual(self.app.state.admission.counts['failed'], 1)

    async def test_incomplete_stream_emits_explicit_error_and_releases_budget(self):
        async def generation(request):
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\ndata: [DONE]\n\n')
        c = self.client(generation)
        r = await self.post(c, stream=True)
        self.assertIn('ended without a terminal result', r.text)
        self.assertLess(r.text.index('"error"'), r.text.index('[DONE]'))
        self.assertEqual(r.text.count('[DONE]'), 1)
        self.assertEqual(self.app.state.admission.counts['failed'], 1)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_unterminated_oversized_stream_emits_separate_error_and_releases_budget(self):
        async def generation(request):
            return httpx.Response(200, content=b'data: ' + b'x' * (1024 * 1024 + 1))
        c = self.client(generation)
        r = await self.post(c, stream=True)
        self.assertIn(b'\n\ndata: {"error":', r.content)
        self.assertIn(b'upstream stream ended without a terminal result', r.content)
        self.assertEqual(self.app.state.admission.counts['failed'], 1)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_oversized_stream_with_separate_terminal_still_succeeds(self):
        async def generation(request):
            content = b'data: {"choices":[{"delta":{"content":"' + b'x' * (1024 * 1024) + b'"}}]}\n\n'
            return httpx.Response(200, content=content + b'data: {"choices":[{"index":0,"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        c = self.client(generation)
        r = await self.post(c, stream=True)
        self.assertNotIn(b'"error"', r.content)
        self.assertEqual(self.app.state.admission.counts['completed'], 1)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_error_after_oversized_partial_stream_starts_a_new_event(self):
        class Interrupted(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: ' + b'x' * (1024 * 1024 + 1)
                raise httpx.ReadError('synthetic transport failure')
        async def generation(request):
            return httpx.Response(200, stream=Interrupted())
        c = self.client(generation)
        r = await self.post(c, stream=True)
        self.assertIn(b'\n\ndata: {"error":', r.content)
        self.assertIn(b'upstream stream interrupted', r.content)
        self.assertEqual(self.app.state.admission.counts['failed'], 1)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_short_text_auto_counting_skips_extra_tokenizer_round_trip(self):
        self.config.max_model_len = 32768
        c = self.client()
        result = await self.post(c)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers['x-oryn-token-budget'], 'estimated')
        self.assertEqual([path for path, _ in self.seen], ['/v1/chat/completions'])

    async def test_high_native_kv_usage_shrinks_admission_without_wiping_hot_prefixes(self):
        self.config.retention = 'kv'
        self.config.max_num_seqs = 4
        self.config.admission_cooldown_seconds = .01
        metrics_seen = asyncio.Event()
        resets = []
        async def backend(request):
            if request.url.path == '/metrics':
                metrics_seen.set()
                return httpx.Response(200, text='vllm:kv_cache_usage_perc 0.99\n')
            if request.url.path.startswith('/reset_'):
                resets.append(request.url.path)
            return httpx.Response(200, json={'success': True})
        original_sleep = asyncio.sleep
        async def short_sleep(delay):
            await original_sleep(.01)
        with patch('budian.gateway.runtime_pressure', return_value=False), patch('budian.gateway.asyncio.sleep', short_sleep):
            app = create_app(self.config, 'private', httpx.MockTransport(backend))
            async with app.router.lifespan_context(app):
                await asyncio.wait_for(metrics_seen.wait(), 1)
                await original_sleep(.03)
                self.assertLess(app.state.admission.limit, 4)
        self.assertEqual(resets, [])

    async def test_chat_and_responses_body_reading_share_total_deadline(self):
        self.config.request_timeout_seconds = 1
        self.client()
        for path in ('/v1/chat/completions', '/v1/responses'):
            messages = []
            first = True
            async def receive():
                nonlocal first
                if first:
                    first = False
                    return {'type':'http.request','body':b'{','more_body':True}
                await asyncio.Event().wait()
            async def send(message):
                messages.append(message)
            scope = {'type':'http','asgi':{'version':'3.0','spec_version':'2.4'},'http_version':'1.1',
                     'method':'POST','path':path,'raw_path':path.encode(),'query_string':b'',
                     'headers':[(b'authorization',b'Bearer test-key')],'server':('test',80),'client':('local',1),'scheme':'http'}
            await asyncio.wait_for(self.app(scope, receive, send), 2)
            self.assertEqual(next(m['status'] for m in messages if m['type']=='http.response.start'), 504)
            self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_completed_backend_response_is_closed_if_cancelled_during_handoff(self):
        self.config.request_timeout_seconds = 1
        entered = asyncio.Event()
        closed = []
        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'{}'
            async def aclose(self):
                closed.append(True)
        async def generation(request):
            await entered.wait()
            return httpx.Response(200, stream=Body())
        async def probe(request):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Simulate a probe swallowing its first task cancellation.
                await asyncio.sleep(2)
            return False
        c = self.client(generation)
        with patch('starlette.requests.Request.is_disconnected', probe):
            response = await asyncio.wait_for(self.post(c), 3)
        self.assertEqual(response.status_code, 504)
        self.assertEqual(closed, [True])
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_cancel_during_preprocessor_finally_cannot_leak_capacity(self):
        entered, finish_count = asyncio.Event(), asyncio.Event()
        async def handler(request):
            if request.url.path == '/tokenize':
                entered.set()
                await finish_count.wait()
                return httpx.Response(200, json={'count':1, 'max_model_len':128})
            return httpx.Response(200, json={})
        app = create_app(self.config, 'private', httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://t',
                                     headers={'Authorization':'Bearer test-key'}) as c:
            task = asyncio.create_task(self.post(c))
            await entered.wait()
            async with app.state.admission_lock:
                finish_count.set()
                await asyncio.sleep(.02)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            status = (await c.get('/v1/oryn/status')).json()
            self.assertEqual(status['preparing_requests'], 0)
            self.assertEqual(status['waiting_requests'], 0)

    async def test_repeated_cancellation_does_not_abandon_queued_ticket_cleanup(self):
        entered, unblock = asyncio.Event(), asyncio.Event()
        async def generation(request):
            entered.set()
            await unblock.wait()
            return httpx.Response(200, json={})
        c = self.client(generation)
        first = asyncio.create_task(self.post(c))
        await entered.wait()
        queued = asyncio.create_task(self.post(c))
        await asyncio.sleep(.02)
        async with self.app.state.admission_lock:
            queued.cancel()
            await asyncio.sleep(.02)
            queued.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await queued
        for _ in range(20):
            if not self.app.state.admission.waiting:
                break
            await asyncio.sleep(.01)
        self.assertEqual(self.app.state.admission.waiting, [])
        unblock.set()
        self.assertEqual((await first).status_code, 200)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)

    async def test_ingress_rejects_before_reading_another_body_and_recovers_after_cancel(self):
        self.config.admission_queue_size = 0
        c = self.client()
        entered = asyncio.Event()
        async def slow_body():
            entered.set()
            yield b'{'
            await asyncio.Event().wait()
        first = asyncio.create_task(c.post('/v1/chat/completions', content=slow_body()))
        await entered.wait()
        reads = []
        async def second_body():
            reads.append(True)
            yield b'{"messages":[]}'
        rejected = await c.post('/v1/chat/completions', content=second_body())
        self.assertEqual(rejected.status_code, 429)
        self.assertEqual(reads, [])
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual((await self.post(c)).status_code, 200)
        status = (await c.get('/v1/oryn/status')).json()
        self.assertEqual(status['ingress_requests'], 0)

    async def test_slow_response_writer_has_bounded_ingress_lifetime(self):
        self.config.request_timeout_seconds = 1
        c = self.client()
        sent = []
        first = True
        async def receive():
            nonlocal first
            if first:
                first = False
                return {'type':'http.request','body':b'{"messages":[{"role":"user","content":"x"}]}','more_body':False}
            await asyncio.Event().wait()
        async def send(message):
            if message['type'] == 'http.response.body' and message.get('body'):
                await asyncio.Event().wait()
            sent.append(message)
        path = '/v1/chat/completions'
        scope = {'type':'http','asgi':{'version':'3.0','spec_version':'2.4'},'http_version':'1.1',
                 'method':'POST','path':path,'raw_path':path.encode(),'query_string':b'',
                 'headers':[(b'authorization',b'Bearer test-key')],'server':('test',80),'client':('local',1),'scheme':'http'}
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(self.app(scope, receive, send), 2)
        self.assertTrue(sent)
        self.assertEqual(self.app.state.ingress.active, 0)
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)
        self.assertEqual((await self.post(c)).status_code, 200)

    async def test_stream_send_failure_explicitly_closes_generator_before_cleanup(self):
        closed, released = [], []
        async def chunks():
            try:
                yield b'data: {"choices":[]}\n\n'
                await asyncio.Event().wait()
            finally:
                closed.append(True)
        async def cleanup():
            self.assertEqual(closed, [True])
            released.append(True)
        async def receive():
            await asyncio.Event().wait()
        async def send(message):
            if message['type'] == 'http.response.body':
                raise OSError('synthetic closed socket')
        response = ManagedStreamingResponse(chunks(), cleanup=cleanup, media_type='text/event-stream')
        with self.assertRaises(ClientDisconnect):
            await response({'type':'http','asgi':{'spec_version':'2.4'}}, receive, send)
        self.assertEqual(closed, [True])
        self.assertEqual(released, [True])


if __name__ == '__main__':
    unittest.main()

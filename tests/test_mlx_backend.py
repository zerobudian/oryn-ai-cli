"""Actual adapter/thread/ASGI execution with a synthetic generator; no Metal/model."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from budian.mlx_backend import Engine, StopFilter, create_app
from test_apple import apple_config


class FixtureEngine(Engine):
    async def load(self):
        self.cleaning = threading.Event()
        self.allow_cleanup = threading.Event()
        self.allow_cleanup.set()
        self.cleaned = 0
        def cleanup():
            self.cleaning.set()
            self.allow_cleanup.wait(3)
            self.cleaned += 1
        self.core = SimpleNamespace(synchronize=lambda:None, clear_cache=cleanup)

    def _check_memory(self):
        pass

    def _responses(self, body, maximum, job):
        for index, text in enumerate(('ab<', 'END', '>private-tail')):
            yield SimpleNamespace(text=text, finish_reason='length' if index==2 else None,
                                  prompt_tokens=7, generation_tokens=index+1)


class MlxAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_deadline_returns_504_while_native_thread_still_owns_guard(self):
        original = self.engine._responses
        first = [True]
        def delayed(body, maximum, job):
            if first[0]:
                first[0] = False
                time.sleep(1.3)
            yield from original(body, maximum, job)
        self.engine._responses = delayed
        self.config.request_timeout_seconds = 1
        response = await asyncio.wait_for(self.client.post('/v1/completions', json={'prompt':'fixture'}), 2)
        self.assertEqual(response.status_code, 504)
        self.assertTrue(self.engine.guard.locked())
        self.assertEqual((await self.client.post('/v1/completions', json={'prompt':'fixture'})).status_code, 429)
        for _ in range(40):
            if not self.engine.guard.locked():
                break
            await asyncio.sleep(.02)
        self.assertFalse(self.engine.guard.locked())
        self.assertEqual((await self.client.post('/v1/completions', json={'prompt':'fixture'})).status_code, 200)

    async def asyncSetUp(self):
        self.config = apple_config()
        self.engine = FixtureEngine(self.config, {})
        self.app = create_app(self.config, 'fixture-key', self.engine)
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url='http://fixture',
                                        headers={'Authorization':'Bearer fixture-key'})

    async def asyncTearDown(self):
        self.engine.allow_cleanup.set()
        await self.client.aclose()
        await self.lifespan.__aexit__(None,None,None)

    async def test_text_stop_usage_and_stream_are_consistent(self):
        body = {'messages':[{'role':'user','content':'synthetic'}], 'stop':['<END>']}
        response = await self.client.post('/v1/chat/completions', json=body)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['choices'][0]['message']['content'],'ab')
        self.assertEqual(response.json()['choices'][0]['finish_reason'],'stop')
        self.assertEqual(response.json()['usage']['total_tokens'],10)
        response = await self.client.post('/v1/chat/completions', json={**body,'stream':True,'stream_options':{'include_usage':True}})
        packets = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: {')]
        self.assertEqual(''.join(p['choices'][0]['delta'].get('content','') for p in packets if p['choices']),'ab')
        self.assertEqual(packets[-1]['usage']['total_tokens'],10)
        self.assertIn('data: [DONE]',response.text)
        self.assertNotIn('private-tail',response.text)
        self.assertEqual(self.engine.cleaned,2)

    async def test_plain_completions_and_backend_authentication(self):
        response=await self.client.post('/v1/completions',json={'prompt':'synthetic','max_tokens':4})
        self.assertEqual(response.json()['object'],'text_completion')
        self.assertEqual(response.json()['choices'][0]['text'],'ab<END>private-tail')
        response=await self.client.post('/v1/completions',json={'prompt':'synthetic'},headers={'Authorization':'wrong'})
        self.assertEqual(response.status_code,401)

    async def test_unsupported_features_fail_before_generation(self):
        for extra in ({'tools':[{'type':'function','function':{'name':'f'}}]}, {'response_format':{'type':'json_object'}},
                      {'stop':''}, {'logprobs':True}, {'frequency_penalty':1}, {'n':2}, {'stream':'yes'}, {'cache_salt':'untrusted'}):
            response=await self.client.post('/v1/completions',json={'prompt':'synthetic',**extra})
            self.assertEqual(response.status_code,400,(extra,response.text))
        self.assertEqual(self.engine.cleaned,0)

    async def test_cancelled_request_keeps_engine_busy_until_cleanup_finishes(self):
        self.engine.allow_cleanup.clear()
        job=self.engine.submit({'prompt':'synthetic'})
        self.assertIsNotNone(job)
        for _ in range(200):
            if self.engine.cleaning.is_set():break
            await asyncio.sleep(.01)
        self.assertTrue(self.engine.cleaning.is_set())
        job.cancel()
        response=await self.client.post('/v1/completions',json={'prompt':'next'})
        self.assertEqual(response.status_code,429)
        self.engine.allow_cleanup.set()
        await asyncio.wrap_future(job.future)
        response=await self.client.post('/v1/completions',json={'prompt':'next'})
        self.assertEqual(response.status_code,200)
        self.assertIsNone(self.engine.job)

    async def test_hung_cancellation_marks_health_unavailable_for_supervisor(self):
        self.engine.allow_cleanup.clear()
        job=self.engine.submit({'prompt':'synthetic'})
        for _ in range(200):
            if self.engine.cleaning.is_set():break
            await asyncio.sleep(.01)
        job.deadline=1.
        self.assertTrue(self.engine.available(now=10.))
        self.assertTrue(job.stopped.is_set())
        self.assertFalse(self.engine.available(now=10.+self.config.shutdown_timeout_seconds))
        response=await self.client.get('/health')
        self.assertEqual(response.status_code,503)
        self.assertFalse(job.future.done())
        self.engine.allow_cleanup.set()

    async def test_actual_asgi_task_cancel_stops_prefill_and_releases_engine(self):
        started=threading.Event()
        def held(body,maximum,job):
            started.set()
            while not job.stopped.wait(.01):
                pass
            yield SimpleNamespace(text='never delivered',finish_reason='stop',prompt_tokens=1,generation_tokens=1)
        self.engine._responses=held
        request=asyncio.create_task(self.client.post('/v1/completions',json={'prompt':'synthetic'}))
        self.assertTrue(await asyncio.to_thread(started.wait,2))
        job=self.engine.job
        request.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await request
        self.assertTrue(job.stopped.is_set())
        await asyncio.wait_for(asyncio.wrap_future(job.future),2)
        self.assertFalse(self.engine.guard.locked())
        self.assertIsNone(self.engine.job)

    async def test_stream_handoff_stops_probe_even_if_it_swallows_task_cancel(self):
        def long_output(body,maximum,job):
            for i in range(100):
                yield SimpleNamespace(text='x',finish_reason='length' if i==99 else None,
                                      prompt_tokens=7,generation_tokens=i+1)
        async def swallowing_probe(request):
            try:await asyncio.sleep(.01)
            except asyncio.CancelledError:pass
            return False
        self.engine._responses=long_output
        with patch('budian.mlx_backend.Request.is_disconnected',swallowing_probe):
            response=await asyncio.wait_for(self.client.post('/v1/completions',json={'prompt':'synthetic','max_tokens':128,'stream':True}),2)
        self.assertEqual(response.status_code,200,response.text)
        parts=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: {')]
        self.assertEqual(''.join(p['choices'][0].get('text','') for p in parts),'x'*100)
        self.assertIn('data: [DONE]',response.text)

    async def test_cleanup_failure_blocks_engine_reuse(self):
        def failed():raise RuntimeError('synthetic cleanup failure')
        self.engine.core.clear_cache=failed
        response=await self.client.post('/v1/completions',json={'prompt':'synthetic'})
        self.assertEqual(response.status_code,503)
        self.assertEqual(response.json()['error']['type'],'server_error')
        response=await self.client.post('/v1/completions',json={'prompt':'next'})
        self.assertEqual(response.status_code,503)

    async def test_shared_gateway_responses_and_stream_accept_mlx_packets(self):
        from budian.gateway import create_app as gateway_app
        async def proxy(request):
            result=await self.client.request(request.method,request.url.path,content=request.content,
                                              headers=dict(request.headers))
            return httpx.Response(result.status_code,headers=result.headers,content=result.content)
        with patch.dict('os.environ',{'BUDIAN_API_KEY':'public-fixture'}):
            app=gateway_app(self.config,'fixture-key',transport=httpx.MockTransport(proxy))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://gateway',
                                         headers={'Authorization':'Bearer public-fixture'}) as client:
                result=await client.post('/v1/responses',json={'input':'synthetic','max_output_tokens':4})
                self.assertEqual(result.status_code,200,result.text)
                self.assertIn('private-tail',str(result.json()['output']))
                result=await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'synthetic'}],
                                                                 'max_tokens':4,'stream':True})
                self.assertEqual(result.status_code,200,result.text)
                self.assertIn('data: [DONE]',result.text)
class StopFilterTests(unittest.TestCase):
    def test_partial_prefix_is_released_at_eof_and_first_stop_wins(self):
        filter=StopFilter(['<END>','stop'])
        self.assertEqual(filter.feed('hello<EN'),('hello',False))
        self.assertEqual(filter.feed('',final=True),('<EN',False))
        self.assertEqual(StopFilter(['<END>','stop']).feed('a stop b <END>'),('a ',True))

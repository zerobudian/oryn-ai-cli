import asyncio
import base64
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.gateway import create_app, cache_pressure
from budian.session_kv import SESSION_KEY


def video_url(format='MP4', payload=None):
    if payload is None:
        payload = (b'\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2'
                   if format == 'MP4' else
                   b'\x1aE\xdf\xa3\x01\x00\x00\x00\x00\x00\x00\x1fB\x86\x81\x01'
                   b'B\xf7\x81\x01B\xf2\x81\x04B\xf3\x81\x08')
    mime = {'MP4': 'mp4', 'WEBM': 'webm'}[format]
    return 'data:video/' + mime + ';base64,' + base64.b64encode(payload).decode('ascii')


def video_part(url, **extra):
    return {'type': 'video_url', 'video_url': {'url': url}, **extra}



class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"BUDIAN_API_KEY": "test-key"})
        self.env.start()
        # Preserve the old static path as an explicit compatibility baseline.
        self.config = Config(state_dir=self.temp.name, adaptive_admission=False, system_prompt_enabled=False, model_identity='oryn')
        self.seen = []
        async def handler(request):
            self.seen.append(request)
            if request.url.path == "/reset_prefix_cache":
                return httpx.Response(200, json={"success": True})
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        self.app = create_app(self.config, "private", httpx.MockTransport(handler))
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test",
                                        headers={"Authorization": "Bearer test-key"})

    async def asyncTearDown(self):
        await self.client.aclose()
        self.env.stop()
        self.temp.cleanup()

    async def post(self, **extra):
        return await self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "private fixture"}], **extra})

    async def test_server_injects_the_session_param_only_when_enabled(self):
        self.config.cpu_kv_cache_gib = 8
        self.config.session_kv_mode = 'observe'
        response = await self.client.post('/v1/chat/completions',
                                          json={'messages': [{'role': 'user', 'content': 'x'}]},
                                          headers={'X-Budian-Session': 'sess-1'})
        self.assertEqual(response.status_code, 200)
        upstream = json.loads(self.seen[-1].content)
        opaque = upstream['kv_transfer_params'][SESSION_KEY]
        self.assertEqual(opaque, upstream['cache_salt'])
        self.assertNotEqual(opaque, 'sess-1')
        await self.client.post('/v1/chat/completions',
                               json={'messages': [{'role': 'user', 'content': 'x'}]},
                               headers={'X-Budian-Session': 'sess-1'})
        self.assertEqual(json.loads(self.seen[-1].content)['kv_transfer_params'][SESSION_KEY], opaque)
        response = await self.client.post('/v1/chat/completions',
                                          json={'messages': [{'role': 'user', 'content': 'x'}]})
        self.assertEqual(response.status_code, 200)
        generated = json.loads(self.seen[-1].content)['kv_transfer_params'][SESSION_KEY]
        self.assertEqual(len(generated), 64)
        self.config.session_kv_mode = 'off'
        response = await self.client.post('/v1/chat/completions',
                                          json={'messages': [{'role': 'user', 'content': 'x'}]},
                                          headers={'X-Budian-Session': 'sess-1'})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn('kv_transfer_params', json.loads(self.seen[-1].content))

    async def test_client_supplied_engine_fields_are_rejected_before_the_engine(self):
        for extra in ({'kv_transfer_params': {'_oryn_session': 'forged'}},
                      {'extra_body': {'kv_transfer_params': {'_oryn_session': 'forged'}}}):
            with self.subTest(extra=extra):
                before = len(self.seen)
                response = await self.post(**extra)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(len(self.seen), before)

    async def test_optional_server_system_prompt_preserves_client_order_and_raw_completions(self):
        self.config.system_prompt = 'server instructions'
        client_messages = [{'role': 'system', 'content': 'client instructions'}, {'role': 'user', 'content': 'hello'}]
        response = await self.client.post('/v1/chat/completions', json={'messages': client_messages})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(self.seen[-1].content)['messages'], client_messages)
        self.config.system_prompt_enabled = True
        response = await self.client.post('/v1/chat/completions', json={'messages': client_messages})
        self.assertEqual(response.status_code, 200)
        messages = json.loads(self.seen[-1].content)['messages']
        self.assertEqual(messages[0]['content'], 'server instructions\n\nclient instructions')
        self.assertEqual(messages[1], client_messages[1])
        response = await self.client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hi'}]})
        self.assertEqual(response.status_code, 200)
        system = json.loads(self.seen[-1].content)['messages'][0]
        self.assertEqual(system['role'], 'system')
        self.assertEqual(system['content'], 'server instructions')
        response = await self.client.post('/v1/completions', json={'prompt': 'raw prompt'})
        self.assertEqual(response.status_code, 200)
        raw = json.loads(self.seen[-1].content)
        self.assertTrue(raw['prompt'].endswith('server instructions\n\nraw prompt'))
        self.assertNotIn('messages', raw)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    async def test_server_system_prompt_preserves_structured_client_system_content(self):
        self.config.system_prompt_enabled = True
        self.config.system_prompt = 'server'
        response = await self.client.post('/v1/chat/completions', json={'messages': [
            {'role': 'system', 'content': [{'type': 'text', 'text': 'client'}]},
            {'role': 'user', 'content': 'hi'}]})
        self.assertEqual(response.status_code, 200)
        content = json.loads(self.seen[-1].content)['messages'][0]['content']
        self.assertEqual(content[0]['text'], 'server')
        self.assertEqual(content[1], {'type': 'text', 'text': 'client'})

    async def test_injected_prompt_is_included_in_backend_token_budget(self):
        self.config.system_prompt_enabled = True
        self.config.system_prompt = 'server budget fixture'
        self.config.adaptive_admission = True
        self.config.admission_token_counting = 'exact'
        observed = []
        def handler(request):
            observed.append((request.url.path, json.loads(request.content)))
            if request.url.path == '/tokenize':
                return httpx.Response(200, json={'count': 32760, 'max_model_len': 32768})
            return httpx.Response(200, json={})
        app = create_app(self.config, 'private', httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers={'Authorization': 'Bearer test-key'}) as client:
            response = await client.post('/v1/chat/completions', json={
                'messages': [{'role': 'system', 'content': 'client'}, {'role': 'user', 'content': 'hi'}],
                'max_tokens': 16})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()['error']['code'], 'context_length_exceeded')
        self.assertEqual([path for path, _ in observed], ['/tokenize'])
        self.assertTrue(observed[0][1]['messages'][0]['content'].endswith('server budget fixture\n\nclient'))

    async def test_zdr_keeps_memory_prefix_namespace_without_content_logs(self):
        self.assertEqual((await self.post()).status_code, 200)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])
        self.assertIn("cache_salt", json.loads(self.seen[0].content))
        self.assertEqual(self.seen[0].headers["authorization"], "Bearer private")

    async def test_zdr_reuses_only_explicit_matching_session_and_can_disable_kv(self):
        for session in ('one','one','other'):
            await self.client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'private fixture'}]},
                                   headers={'X-Budian-Session':session})
        salts=[json.loads(row.content)['cache_salt'] for row in self.seen]
        self.assertEqual(salts[0],salts[1])
        self.assertNotEqual(salts[0],salts[2])
        self.assertFalse((Path(self.temp.name)/'requests.jsonl').exists())
        config=Config(state_dir=self.temp.name,adaptive_admission=False,kv_retention_enabled=False)
        captured=[]
        def handler(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200,json={'choices':[]})
        app=create_app(config,'private',httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app),base_url='http://test',headers={'Authorization':'Bearer test-key'}) as client:
            self.assertEqual((await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'text'}]})).status_code,200)
        self.assertNotIn('cache_salt',captured[0])

    async def test_blank_session_headers_use_distinct_private_namespaces(self):
        body = {'messages': [{'role': 'user', 'content': 'private fixture'}]}
        for headers in ({}, {'X-Budian-Session': ''}, {'X-Budian-Session': ''},
                        {'X-Budian-Session': '   '}):
            response = await self.client.post('/v1/chat/completions', json=body, headers=headers)
            self.assertEqual(response.status_code, 200)
        salts = [json.loads(row.content)['cache_salt'] for row in self.seen]
        self.assertEqual(len(set(salts)), len(salts))

    async def test_oversized_session_header_is_rejected_even_if_blank(self):
        body = {'messages': [{'role': 'user', 'content': 'private fixture'}]}
        for session in ('x' * 257, ' ' * 257):
            response = await self.client.post('/v1/chat/completions', json=body,
                                              headers={'X-Budian-Session': session})
            self.assertEqual(response.status_code, 400)
        self.assertEqual(self.seen, [])

    async def test_auth_and_engine_field_rejection(self):
        r = await self.client.post("/v1/chat/completions", headers={"Authorization": "Bearer wrong"}, json={})
        self.assertEqual(r.status_code, 401)
        self.assertEqual((await self.post(cache_salt="steal")).status_code, 400)
        self.assertEqual((await self.post(n=5)).status_code, 400)
        self.assertEqual((await self.post(max_tokens=999999)).status_code, 400)
        self.assertEqual(self.seen, [])

    async def test_image_input_requires_checkpoint_validation(self):
        r = await self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]})
        self.assertEqual(r.status_code, 400)

    async def test_overload_returns_429_and_releases_slot(self):
        entered, unblock = asyncio.Event(), asyncio.Event()
        async def handler(request):
            entered.set()
            await unblock.wait()
            return httpx.Response(200, json={})
        self.config.max_num_seqs = 1
        app = create_app(self.config, "private", httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            request = {"messages": [{"role": "user", "content": "test"}]}
            task = asyncio.create_task(client.post("/v1/chat/completions", json=request))
            await entered.wait()
            observed = (await client.get('/v1/oryn/status')).json()
            self.assertEqual(observed['active_requests'], 1)
            self.assertEqual(observed['workload_objective'], 'latency')
            self.assertEqual((await client.post("/v1/chat/completions", json=request)).status_code, 429)
            unblock.set()
            self.assertEqual((await task).status_code, 200)
            self.assertEqual((await client.post("/v1/chat/completions", json=request)).status_code, 200)

    async def test_cache_namespaces_and_idle_reset(self):
        self.config.retention = "kv"
        self.config.cache_ttl_seconds = 1
        captured = []
        async def handler(request):
            captured.append(request)
            return httpx.Response(200, json={"success": True})
        now = [0.0]
        app = create_app(self.config, "private", httpx.MockTransport(handler), clock=lambda: now[0])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            body = {"messages": [{"role": "user", "content": "test"}]}
            for session in ("a", "a", "b"):
                await client.post("/v1/chat/completions", json=body, headers={"x-budian-session": session})
            salts = [json.loads(x.content)["cache_salt"] for x in captured]
            self.assertEqual(salts[0], salts[1])
            self.assertNotEqual(salts[0], salts[2])
            now[0] = 2.0
            await client.post("/v1/chat/completions", json=body)
            self.assertEqual(captured[-2].url.path, "/reset_prefix_cache")

    async def test_malformed_requests_are_rejected_before_backend(self):
        for extra in ({"temperature": "hot"}, {"top_p": 0}, {"n": True}, {"frequency_penalty": 3}, {"stream": 1}):
            self.assertEqual((await self.post(**extra)).status_code, 400)
        for message in ({"role": "bogus", "content": "test"}, {"role": "user", "content": {"url": "http://example.com"}}):
            r = await self.client.post("/v1/chat/completions", json={"messages": [message]})
            self.assertEqual(r.status_code, 400)
        self.assertEqual(self.seen, [])

    async def test_invalid_base64_is_rejected_when_vision_enabled(self):
        self.config.vision_enabled = True
        r = await self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,not%%%base64"}}]}]})
        self.assertEqual(r.status_code, 400)

    async def test_duplicate_images_validate_once_per_request_and_count_limits_apply(self):
        from budian.vision import validate_inline
        self.config.vision_enabled=True
        part={'type':'image_url','image_url':{'url':'data:image/png;base64,AAAA'}}
        body={'messages':[{'role':'user','content':[part,part]}]}
        with patch('budian.gateway.validate_inline',wraps=validate_inline) as validate:
            response=await self.client.post('/v1/chat/completions',json=body)
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(validate.call_count,1)
            response=await self.client.post('/v1/chat/completions',json=body)
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(validate.call_count,2)  # no cross-request validation cache
        self.config.vision_max_images=1
        self.assertEqual((await self.client.post('/v1/chat/completions',json=body)).status_code,413)

    async def test_image_binary_byte_limit_rejects_before_forward(self):
        self.config.vision_enabled=True
        self.config.vision_max_image_bytes=2
        response=await self.post(messages=[{'role':'user','content':[{'type':'image_url',
                                   'image_url':{'url':'data:image/png;base64,AAAA'}}]}])
        self.assertEqual(response.status_code,413)
        self.assertEqual(self.seen,[])
        self.assertEqual(self.seen, [])

    async def test_video_parts_pass_through_in_canonical_and_string_forms(self):
        self.config.vision_enabled = True
        self.config.inference_backend = 'vllm'
        url = video_url()
        part = video_part(url, fps=2)
        response = await self.client.post('/v1/chat/completions', json={
            'messages': [{'role': 'user', 'content': [part]}]})
        self.assertEqual(response.status_code, 200, response.text)
        sent = json.loads([r for r in self.seen if r.url.path == '/v1/chat/completions'][-1].content)
        sent_part = sent['messages'][0]['content'][0]
        self.assertEqual(sent_part['type'], 'video_url')
        self.assertEqual(sent_part['video_url'], {'url': url})
        self.assertEqual(sent_part['fps'], 2)
        self.assertRegex(sent_part['uuid'], r'^[0-9a-f]{64}$')
        # Compatibility mode also accepts the string shorthand.
        response = await self.client.post('/v1/chat/completions', json={
            'messages': [{'role': 'user', 'content': [{'type': 'video_url', 'video_url': url}]}]})
        self.assertEqual(response.status_code, 200, response.text)
        sent = json.loads([r for r in self.seen if r.url.path == '/v1/chat/completions'][-1].content)
        self.assertEqual(sent['messages'][0]['content'][0]['video_url'], {'url': url})

    async def test_invalid_video_inputs_are_rejected_before_backend(self):
        self.config.vision_enabled = True
        self.config.inference_backend = 'vllm'
        png = base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'\0' * 16).decode()
        for url in ('https://example.invalid/video.mp4', 'file:///tmp/video.mp4',
                    '/tmp/video.mp4', 'data:video/mp4;base64,not%%%base64',
                    'data:video/mp4;base64,' + png, []):
            with self.subTest(url=url):
                before = len(self.seen)
                response = await self.client.post('/v1/chat/completions', json={
                    'messages': [{'role': 'user', 'content': [video_part(url)]}]})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(len(self.seen), before)
        for part in ({'type': 'video_url'}, {'type': 'video_url', 'video_url': ['x']}):
            response = await self.client.post('/v1/chat/completions', json={
                'messages': [{'role': 'user', 'content': [part]}]})
            self.assertEqual(response.status_code, 400)

    async def test_video_count_byte_and_total_limits(self):
        self.config.vision_enabled = True
        self.config.inference_backend = 'vllm'
        url = video_url()
        size = len(base64.b64decode(url.split(',', 1)[1]))
        body = {'messages': [{'role': 'user', 'content': [video_part(url), video_part(url)]}]}
        self.config.vision_max_videos = 1
        response = await self.client.post('/v1/chat/completions', json=body)
        self.assertEqual(response.status_code, 413)
        self.config.vision_max_videos = 4
        self.config.vision_max_total_video_bytes = size * 2 - 1
        response = await self.client.post('/v1/chat/completions', json=body)
        self.assertEqual(response.status_code, 413)
        self.config.vision_max_total_video_bytes = 16 * 1024 * 1024
        self.config.vision_max_video_bytes = 2
        response = await self.client.post('/v1/chat/completions', json=body)
        self.assertEqual(response.status_code, 413)
        self.assertFalse([r for r in self.seen if r.url.path == '/v1/chat/completions'])

    async def test_video_fps_bounds_are_validated(self):
        self.config.vision_enabled = True
        self.config.inference_backend = 'vllm'
        url = video_url()
        for fps in (0, 121, 120.5, True, '2', []):
            with self.subTest(fps=fps):
                response = await self.client.post('/v1/chat/completions', json={
                    'messages': [{'role': 'user', 'content': [video_part(url, fps=fps)]}]})
                self.assertEqual(response.status_code, 400)
        for part in (video_part(url, fps=2) | {'video_url': {'url': url, 'fps': 3}},
                     {'type': 'video_url', 'video_url': {'url': url, 'fps': 0}}):
            response = await self.client.post('/v1/chat/completions', json={
                'messages': [{'role': 'user', 'content': [part]}]})
            self.assertEqual(response.status_code, 400)
        response = await self.client.post('/v1/chat/completions', json={
            'messages': [{'role': 'user', 'content': [video_part(url, fps=120)]}]})
        self.assertEqual(response.status_code, 200, response.text)

    async def test_video_requires_enabled_vision_and_vllm_backend(self):
        url = video_url()
        body = {'messages': [{'role': 'user', 'content': [video_part(url)]}]}
        self.assertEqual((await self.client.post('/v1/chat/completions', json=body)).status_code, 400)
        self.config.vision_enabled = True
        self.config.inference_backend = 'mlx'
        self.assertEqual((await self.client.post('/v1/chat/completions', json=body)).status_code, 400)
        self.assertFalse(self.seen)

    async def test_video_prompt_budget_is_estimated_without_tokenize(self):
        self.config.vision_enabled = True
        self.config.inference_backend = 'vllm'
        self.config.adaptive_admission = True
        self.config.admission_token_counting = 'exact'
        observed = []
        def handler(request):
            observed.append(request.url.path)
            if request.url.path == '/tokenize':
                return httpx.Response(200, json={'count': 8, 'max_model_len': 32768})
            return httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}}]})
        app = create_app(self.config, 'private', httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers={'Authorization': 'Bearer test-key'}) as client:
            response = await client.post('/v1/chat/completions', json={
                'messages': [{'role': 'user', 'content': [video_part(video_url())]}]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers['x-oryn-token-budget'], 'estimated')
        self.assertNotIn('/tokenize', observed)

    async def test_video_uuid_session_salt_and_multimodal_reset(self):
        self.config.vision_enabled = True
        self.config.inference_backend = 'vllm'
        url = video_url()
        body = {'messages': [{'role': 'user', 'content': [video_part(url)]}]}
        await self.client.post('/v1/chat/completions', json=body)
        await self.client.post('/v1/chat/completions', json=body)
        chats = [r for r in self.seen if r.url.path == '/v1/chat/completions']
        uuids = [json.loads(r.content)['messages'][0]['content'][0]['uuid'] for r in chats]
        self.assertNotEqual(uuids[0], uuids[1])  # ZDR uses request-local random UUIDs.
        self.assertTrue(any(r.url.path == '/reset_mm_cache' for r in self.seen))
        self.assertTrue(any(r.url.path == '/reset_encoder_cache' for r in self.seen))

        self.config.retention = 'data_retention'
        captured = []
        def handler(request):
            if request.url.path == '/v1/chat/completions':
                captured.append(json.loads(request.content))
            return httpx.Response(200, json={'choices': []})
        app = create_app(self.config, 'private', httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers={'Authorization': 'Bearer test-key'}) as client:
            for session in ('one', 'one', 'two'):
                await client.post('/v1/chat/completions', json=body,
                                  headers={'X-Budian-Session': session})
        retained = [row['messages'][0]['content'][0]['uuid'] for row in captured]
        self.assertEqual(retained[0], retained[1])
        self.assertNotEqual(retained[0], retained[2])

    async def test_inference_timeout_still_returns_error(self):
        async def handler(request):
            raise httpx.ReadTimeout("synthetic inference timeout")
        app = create_app(self.config, "private", httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            r = await client.post("/v1/chat/completions", json={"messages": [{"role":"user","content":"test"}]})
        self.assertEqual(r.status_code, 504)

    async def test_failed_reset_keeps_expired_cache_closed(self):
        self.config.retention = "kv"
        now = [0]
        seen = []
        async def handler(request):
            seen.append(request.url.path)
            return httpx.Response(500, json={})
        app = create_app(self.config, "private", httpx.MockTransport(handler), clock=lambda: now[0])
        now[0] = 10000
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            for _ in range(2):
                r = await client.post("/v1/chat/completions", json={"messages": [{"role":"user","content":"test"}]})
                self.assertEqual(r.status_code, 503)
        self.assertEqual(seen, ["/reset_prefix_cache", "/reset_prefix_cache"])

    async def test_health_does_not_report_ready_after_failed_cache_maintenance(self):
        self.config.retention = "kv"
        now = [0]
        async def handler(request):
            return httpx.Response(200, json={"success": False})
        app = create_app(self.config, "private", httpx.MockTransport(handler), clock=lambda: now[0])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                                     headers={"Authorization": "Bearer test-key"}) as client:
            self.assertEqual((await client.get('/health')).status_code, 200)
            now[0] = 901
            self.assertEqual((await client.post('/v1/chat/completions', json={"messages": [{"role": "user", "content": "x"}]})).status_code, 503)
            result = await client.get('/health')
            self.assertEqual(result.status_code, 503)
            self.assertTrue(result.json()['cache_maintenance_pending'])

    async def test_content_logging_is_only_in_explicit_log_mode(self):
        self.config.retention = "data_retention"
        app = create_app(self.config, "private", httpx.MockTransport(lambda request: httpx.Response(200, json={})))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            r = await client.post("/v1/chat/completions", json={"messages": [{"role":"user","content":"explicit log fixture"}]})
            self.assertEqual(r.status_code, 200)
        p = Path(self.temp.name) / "requests.jsonl"
        self.assertIn("explicit log fixture", p.read_text())
        self.assertEqual(p.stat().st_mode & 0o777, 0o600)

    async def test_retained_content_excludes_internal_session_metadata(self):
        self.config.retention = 'data_retention'
        self.config.cpu_kv_cache_gib = 8
        self.config.session_kv_mode = 'observe'
        response = await self.client.post('/v1/chat/completions',
            json={'messages': [{'role': 'user', 'content': 'retained fixture'}]},
            headers={'X-Budian-Session': 'private-session-header'})
        self.assertEqual(response.status_code, 200)
        upstream = json.loads(self.seen[-1].content)
        self.assertNotEqual(upstream['kv_transfer_params'][SESSION_KEY], 'private-session-header')
        self.assertEqual(upstream['kv_transfer_params'][SESSION_KEY], upstream['cache_salt'])
        logged = (Path(self.temp.name) / 'requests.jsonl').read_text()
        self.assertIn('retained fixture', logged)
        self.assertNotIn('private-session-header', logged)
        record = json.loads(logged)['request']
        self.assertNotIn('cache_salt', record)
        self.assertNotIn('kv_transfer_params', record)

    async def test_slow_retention_write_does_not_block_loop_or_release_cancelled_slot_early(self):
        self.config.retention = 'data_retention'
        self.config.max_num_seqs = 1
        entered, unblock = threading.Event(), threading.Event()
        def slow_write(directory, body, lock):
            entered.set()
            if not unblock.wait(10):
                raise TimeoutError('test log writer timed out')
        app = create_app(self.config, 'private', httpx.MockTransport(lambda request: httpx.Response(200, json={})))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers={'Authorization': 'Bearer test-key'}) as client:
            with patch('budian.gateway.append_request_log', side_effect=slow_write):
                task = asyncio.create_task(client.post('/v1/chat/completions', json={
                    'messages': [{'role': 'user', 'content': 'retention fixture'}]}))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                    health = await asyncio.wait_for(client.get('/health'), 2)
                    self.assertEqual(health.status_code, 200)
                    task.cancel()
                    await asyncio.sleep(.05)
                    status = await client.get('/v1/oryn/status')
                    self.assertEqual(status.json()['active_requests'], 1)
                finally:
                    unblock.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                status = await client.get('/v1/oryn/status')
                self.assertEqual(status.json()['active_requests'], 0)

    async def test_concurrent_retained_requests_write_complete_json_records(self):
        self.config.retention = 'data_retention'
        self.config.max_num_seqs = 8
        app = create_app(self.config, 'private', httpx.MockTransport(lambda request: httpx.Response(200, json={})))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers={'Authorization': 'Bearer test-key'}) as client:
            replies = await asyncio.gather(*(client.post('/v1/chat/completions', json={
                'messages': [{'role': 'user', 'content': f'record-{i}-' + 'x' * 10000}]}) for i in range(6)))
        self.assertTrue(all(reply.status_code == 200 for reply in replies))
        records = [json.loads(line) for line in (Path(self.temp.name) / 'requests.jsonl').read_text().splitlines()]
        self.assertEqual({row['request']['messages'][-1]['content'].split('-')[1] for row in records},
                         {str(i) for i in range(6)})

    async def test_unhashable_roles_and_parts_return_400(self):
        for message in ({"role": [], "content": "test"}, {"role": "user", "content": [{"type": {}}]}):
            response = await self.client.post("/v1/chat/completions", json={"messages": [message]})
            self.assertEqual(response.status_code, 400)
        self.assertFalse(self.seen)

    async def test_log_symlink_is_rejected_without_modifying_target(self):
        self.config.retention = "logs_and_kv"
        target = Path(self.temp.name) / "target"
        target.write_text("unchanged")
        (Path(self.temp.name) / "requests.jsonl").symlink_to(target)
        response = await self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(target.read_text(), "unchanged")

    def test_engine_pressure_uses_pool_gauge_not_reserved_vram(self):
        self.assertTrue(cache_pressure('vllm:kv_cache_usage_perc{engine="0"} 0.96\n', .95))
        self.assertFalse(cache_pressure('vllm:kv_cache_usage_perc 0.5\nvllm:kv_cache_usage_perc NaN\n', .95))
        self.assertTrue(cache_pressure('vllm:kv_cache_usage_perc{engine="0"} 0.96 123456789\n', .95))

    async def test_cache_epoch_rotates_session_salt_after_reset(self):
        self.config.retention = "kv"
        now = [0]
        captured = []
        async def handler(request):
            if request.url.path.endswith("completions"):
                captured.append(json.loads(request.content)["cache_salt"])
            return httpx.Response(200, json={"success": True})
        app = create_app(self.config, "private", httpx.MockTransport(handler), clock=lambda: now[0])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key", "x-budian-session": "same"}) as client:
            for moment in (0, 901):
                now[0] = moment
                await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "test"}]})
        self.assertNotEqual(*captured)

    async def test_http_200_false_reset_is_not_success(self):
        self.config.retention = "kv"
        now = [0]
        seen = []
        async def handler(request):
            seen.append(request.url.path)
            return httpx.Response(200, json={"success": False})
        app = create_app(self.config, "private", httpx.MockTransport(handler), clock=lambda: now[0])
        now[0] = 901
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            for _ in range(2):
                self.assertEqual((await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "test"}]})).status_code, 503)
        self.assertEqual(seen, ["/reset_prefix_cache", "/reset_prefix_cache"])

    async def test_zdr_vision_uses_unique_uuids_and_clears_encoder_states(self):
        self.config.vision_enabled = True
        seen = []
        async def handler(request):
            seen.append(request)
            return httpx.Response(200, json={})
        app = create_app(self.config, "private", httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            body = {"messages": [{"role": "user", "content": [{"type": "image_url", "uuid": "attacker", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}
            for _ in range(2):
                self.assertEqual((await client.post("/v1/chat/completions", json=body)).status_code, 200)
        ids = [json.loads(r.content)["messages"][-1]["content"][0]["uuid"] for r in seen if r.url.path.endswith("completions")]
        self.assertNotEqual(*ids)
        self.assertNotIn("attacker", ids)
        self.assertEqual([r.url.path for r in seen].count("/reset_encoder_cache"), 2)
        self.assertEqual([r.url.path for r in seen].count("/reset_mm_cache"), 2)

    async def test_zdr_text_requests_do_not_reset_unused_vision_caches(self):
        self.config.vision_enabled = True
        app = create_app(self.config, "private", httpx.MockTransport(
            lambda request: (self.seen.append(request) or httpx.Response(200, json={}))))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test",
                headers={"Authorization": "Bearer test-key"}) as client:
            for _ in range(3):
                result = await client.post('/v1/chat/completions', json={"messages": [{"role": "user", "content": "text"}]})
                self.assertEqual(result.status_code, 200)
        self.assertEqual([r.url.path for r in self.seen], ['/v1/chat/completions'] * 3)

    async def test_zdr_mixed_requests_clear_vision_only_after_all_requests_drain(self):
        entered, finish = asyncio.Event(), asyncio.Event()
        seen = []
        async def handler(request):
            seen.append(request.url.path)
            if request.url.path.endswith('completions') and isinstance(json.loads(request.content)['messages'][-1]['content'], list):
                entered.set()
                await finish.wait()
            return httpx.Response(200, json={})
        app = create_app(Config(vision_enabled=True, max_num_seqs=2, adaptive_admission=False), 'private', httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers={'Authorization': 'Bearer test-key'}) as client:
            image = {'messages': [{'role': 'user', 'content': [{'type': 'image_url',
                'image_url': {'url': 'data:image/png;base64,AAAA'}}]}]}
            task = asyncio.create_task(client.post('/v1/chat/completions', json=image))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                result = await client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'text'}]})
                self.assertEqual(result.status_code, 200)
                self.assertEqual(seen, ['/v1/chat/completions'] * 2)
            finally:
                finish.set()
                await task
            self.assertEqual(seen[-2:], ['/reset_mm_cache', '/reset_encoder_cache'])

    async def test_failed_vision_clear_still_blocks_text_until_a_successful_retry(self):
        failed, generated = [True], []
        def handler(request):
            if request.url.path.endswith('completions'):
                generated.append(True)
            status = 500 if request.url.path == '/reset_mm_cache' and failed[0] else 200
            return httpx.Response(status, json={})
        app = create_app(Config(vision_enabled=True), 'private', httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test',
                                     headers={'Authorization': 'Bearer test-key'}) as client:
            image = {'messages': [{'role': 'user', 'content': [{'type': 'image_url',
                'image_url': {'url': 'data:image/png;base64,AAAA'}}]}]}
            self.assertEqual((await client.post('/v1/chat/completions', json=image)).status_code, 200)
            text = {'messages': [{'role': 'user', 'content': 'text'}]}
            self.assertEqual((await client.post('/v1/chat/completions', json=text)).status_code, 503)
            self.assertEqual(len(generated), 1)
            failed[0] = False
            self.assertEqual((await client.post('/v1/chat/completions', json=text)).status_code, 200)
            self.assertEqual(len(generated), 2)

    async def test_completion_endpoint_rejects_unvalidated_messages(self):
        r = await self.client.post("/v1/completions", json={"prompt": "test", "messages": {"malformed": True}})
        self.assertEqual(r.status_code, 400)

    async def test_nonstandard_nonfinite_json_is_rejected_before_transport(self):
        response = await self.client.post("/v1/chat/completions", content=b'{"messages":[{"role":"user","content":"test"}],"temperature":NaN}')
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.seen, [])

    async def test_lone_surrogates_are_client_errors_before_logging_or_transport(self):
        for route, body in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "\ud800"}]}),
                            ("/v1/completions", {"prompt": "\ud800"}),
                            ("/v1/responses", {"input": "\ud800"})):
            response = await self.client.post(route, content=json.dumps(body).encode())
            self.assertEqual(response.status_code, 400)
        self.assertEqual(self.seen, [])
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])
        self.assertEqual((await self.post()).status_code, 200)

    async def test_deep_json_and_overflowing_numbers_return_400_without_backend_work(self):
        for route in ("/v1/chat/completions", "/v1/responses"):
            for depth in (600, 2000):
                raw = b'{"messages":[{"role":"user","content":"test"}],"input":"test","metadata":' + b'[' * depth + b'0' + b']' * depth + b'}'
                response = await self.client.post(route, content=raw)
                self.assertEqual(response.status_code, 400)
            raw = b'{"messages":[{"role":"user","content":"test"}],"input":"test","seed":1e9999}'
            self.assertEqual((await self.client.post(route, content=raw)).status_code, 400)
        self.assertEqual(self.seen, [])

    async def test_huge_integer_sampling_parameters_return_400_and_do_not_leak_slots(self):
        for route in ("/v1/chat/completions", "/v1/completions", "/v1/responses"):
            payload = {"input": "test"} if route.endswith("responses") else (
                {"prompt": "test"} if route == "/v1/completions" else
                {"messages": [{"role": "user", "content": "test"}]})
            for name in ("temperature", "top_p", "presence_penalty", "frequency_penalty"):
                for number in (10**400, -(10**400)):
                    result = await self.client.post(route, json={**payload, name: number})
                    self.assertEqual(result.status_code, 400)
        self.assertEqual(self.seen, [])
        self.assertEqual((await self.post()).status_code, 200)


class VllmSessionContractTests(unittest.TestCase):
    def test_pinned_engine_passes_gateway_session_params_to_offload_manager(self):
        root = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/workspace/vllm-current')) / 'vllm'
        paths = [root / 'entrypoints/openai/chat_completion/protocol.py',
                 root / 'entrypoints/openai/completion/protocol.py',
                 root / 'v1/request.py',
                 root / 'distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py']
        if not all(path.is_file() for path in paths):
            self.skipTest('pinned vLLM source snapshot is unavailable')
        chat, completion, request, scheduler = (path.read_text() for path in paths)
        for protocol in (chat, completion):
            self.assertIn('extra_args["kv_transfer_params"] = self.kv_transfer_params', protocol)
        self.assertIn('self.kv_transfer_params = sampling_params.extra_args.get(', request)
        self.assertIn('kv_transfer_params=params,', scheduler)
        self.assertIn('params = req.kv_transfer_params', scheduler)


if __name__ == "__main__":
    unittest.main()

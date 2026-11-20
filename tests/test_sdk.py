"""Real pinned SDK at the gateway boundary; backend output is an explicit fixture."""
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI, APIError, AuthenticationError, RateLimitError
from PIL import Image
import uvicorn

from budian.config import Config
from budian.gateway import create_app
from budian.response_client import final_response, final_response_async, ResponseStreamError


class SDKTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_sdk_receives_constitution_in_chat_and_responses(self):
        self.config.system_prompt_enabled = True
        result = await self.sdk.chat.completions.create(model='budian', messages=[
            {'role': 'system', 'content': 'client fixture'}, {'role': 'user', 'content': 'hi'}])
        self.assertEqual(result.choices[0].message.content, 'hello')
        prompt = self.seen[-1]['messages'][0]['content']
        self.assertIn('Oryn Behavioral Constitution', prompt)
        self.assertRegex(prompt, r'Current UTC time: \d{4}-\d\d-\d\d \d\d:\d\d UTC')
        self.assertTrue(prompt.endswith('client fixture'))
        self.assertNotIn('CODEX_ONLY', prompt)
        response = await self.sdk.responses.create(model='budian', input='hi', instructions='responses fixture')
        self.assertEqual(response.output_text, 'hello')
        self.assertTrue(self.seen[-1]['messages'][0]['content'].endswith('responses fixture'))

    async def test_project_collector_handles_real_sdk_incomplete_and_failed_stream(self):
        for mode,status in (('text','completed'),('length','incomplete')):
            self.mode=mode
            async with self.sdk.responses.stream(model='budian',input='hi') as stream:
                result=await final_response_async(stream)
            self.assertEqual(result.status,status)
            self.assertEqual(result.output_text,'hello')
        self.mode='broken'
        stream=await self.sdk.responses.create(model='budian',input='hi',stream=True)
        with self.assertRaises(ResponseStreamError):await final_response_async(stream)

    async def test_real_sdk_inline_image_chat_and_responses_preserve_detail(self):
        self.config.vision_enabled = True
        binary = io.BytesIO()
        with Image.new('RGB', (2, 2), 'blue') as image:
            image.save(binary, format='PNG')
        url = 'data:image/png;base64,'+base64.b64encode(binary.getvalue()).decode()
        await self.sdk.chat.completions.create(model='budian', messages=[{'role':'user','content':[
            {'type':'image_url','image_url':{'url':url,'detail':'high'}}]}])
        chat_image = self.seen[-1]['messages'][-1]['content'][0]['image_url']
        result = await self.sdk.responses.create(model='budian', input=[{'role':'user','content':[
            {'type':'input_image','image_url':url,'detail':'high'}]}])
        response_image = self.seen[-1]['messages'][-1]['content'][0]['image_url']
        self.assertEqual(response_image, chat_image)
        self.assertEqual(result.output_text, 'hello')
        state = await self.http.get('http://fixture/v1/oryn/status', headers={'Authorization':'Bearer fixture-key'})
        self.assertEqual(state.status_code, 200)
        self.assertNotIn(url, state.text)
        count = len(self.seen)
        invalid = await self.http.post('http://fixture/v1/responses', headers={'Authorization':'Bearer fixture-key'},
            json={'input':[{'role':'user','content':[{'type':'input_image','image_url':{'url':url,'detail':'low'},'detail':'high'}]}]})
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(len(self.seen), count)

    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, BUDIAN_API_KEY='fixture-key')
        self.env.start()
        self.mode = 'text'
        self.seen = []
        self.config = Config(max_model_len=128, max_output_tokens=16, max_num_seqs=1, system_prompt_enabled=False,
                             state_dir=self.temp.name)
        self.app = create_app(self.config, 'private', httpx.MockTransport(self.backend))
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app))
        self.sdk = AsyncOpenAI(api_key='fixture-key', base_url='http://fixture/v1',
                               http_client=self.http, max_retries=0, _strict_response_validation=True)

    async def asyncTearDown(self):
        await self.sdk.close()
        self.assertEqual(self.app.state.admission.reserved_tokens, 0)
        self.assertEqual(self.app.state.admission.waiting, [])
        from budian.performance import PerformanceStats
        expected = PerformanceStats(0).snapshot(0)
        for path in Path(self.temp.name).iterdir():
            self.assertIn(path.name, {'performance.jsonl', 'performance.jsonl.1'})
            for line in path.read_text().splitlines():
                record = json.loads(line)
                self.assertEqual(set(record), set(expected))
                self.assertEqual(record['scope'], expected['scope'])
                self.assertNotIn('hello', line)
                self.assertNotIn('chatcmpl_fixture', line)
                self.assertNotIn('data:image', line)
        self.env.stop()
        self.temp.cleanup()

    def backend(self, request):
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'count': 5, 'max_model_len': 128})
        if request.url.path.startswith('/reset_'):
            return httpx.Response(200, json={'success': True})
        body = json.loads(request.content)
        self.seen.append(body)
        if self.mode == 'overload':
            return httpx.Response(429)
        tool = {'id': 'call_fixture', 'type': 'function', 'function': {'name': 'calc', 'arguments': '{"x":1}'}}
        message = {'role': 'assistant', 'content': None, 'tool_calls': [tool]} if self.mode == 'tool' else {'role': 'assistant', 'content': 'hello'}
        finish = 'tool_calls' if self.mode == 'tool' else ('length' if self.mode == 'length' else 'stop')
        value = {'id': 'chatcmpl_fixture', 'object': 'chat.completion', 'created': 0, 'model': 'budian',
                 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
                 'usage': {'prompt_tokens': 5, 'completion_tokens': 1, 'total_tokens': 6}}
        if not body.get('stream'):
            return httpx.Response(200, json=value)
        delta = {'tool_calls': [{'index': 0, **tool}]} if self.mode == 'tool' else {'content': 'hello'}
        values = [{'id': 'chatcmpl_fixture', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'budian',
                   'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]}]
        if self.mode != 'broken':
            values.append({**values[0], 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}], 'usage': value['usage']})
        data = b''.join(b'data: '+json.dumps(v).encode()+b'\n\n' for v in values)+b'data: [DONE]\n\n'
        return httpx.Response(200, content=data, headers={'Content-Type': 'text/event-stream'})

    async def test_strict_sdk_text_tools_sampling_and_stateless_errors(self):
        chat = await self.sdk.chat.completions.create(model='budian', messages=[{'role': 'user', 'content': 'hi'}])
        self.assertEqual(chat.choices[0].message.content, 'hello')
        response = await self.sdk.responses.create(model='budian', input='hi', parallel_tool_calls=False)
        self.assertEqual(response.output_text, 'hello')
        self.assertFalse(response.parallel_tool_calls)
        self.assertEqual(response.tools, [])
        self.assertEqual(response.usage.input_tokens_details.cache_write_tokens, 0)
        self.mode = 'tool'
        response = await self.sdk.responses.create(model='budian', input='hi', parallel_tool_calls=False,
            tools=[{'type': 'function', 'name': 'calc', 'parameters': {'type': 'object'}}],
            tool_choice={'type': 'function', 'name': 'calc'})
        self.assertEqual(response.output[0].call_id, 'call_fixture')
        self.assertEqual(response.tool_choice.name, 'calc')
        self.assertEqual(response.tools[0].name, 'calc')
        self.assertFalse(self.seen[-1]['parallel_tool_calls'])
        from openai import BadRequestError
        with self.assertRaises(BadRequestError):
            await self.sdk.responses.create(model='budian', input='hi', previous_response_id='resp_missing')
        count = len(self.seen)
        with self.assertRaises(BadRequestError):
            await self.sdk.responses.create(model='budian', input='hi', include=['message.output_text.logprobs'])
        self.assertEqual(len(self.seen), count)

    async def test_real_sdk_tool_result_round_trip_on_chat_and_responses(self):
        self.mode = 'tool'
        first = await self.sdk.chat.completions.create(model='budian', messages=[{'role': 'user', 'content': 'calculate'}],
            tools=[{'type': 'function', 'function': {'name': 'calc', 'parameters': {'type': 'object'}}}])
        assistant = first.choices[0].message.model_dump(exclude_none=True)
        self.mode = 'text'
        final = await self.sdk.chat.completions.create(model='budian', messages=[
            {'role': 'user', 'content': 'calculate'}, assistant,
            {'role': 'tool', 'tool_call_id': 'call_fixture', 'content': 'calculation failed'}])
        self.assertEqual(final.choices[0].message.content, 'hello')
        self.assertEqual(self.seen[-1]['messages'][-1]['tool_call_id'], 'call_fixture')
        self.assertEqual(self.seen[-1]['messages'][-1]['content'], 'calculation failed')
        self.mode = 'tool'
        first = await self.sdk.responses.create(model='budian', input='calculate',
            tools=[{'type': 'function', 'name': 'calc', 'parameters': {'type': 'object'}}])
        self.mode = 'text'
        final = await self.sdk.responses.create(model='budian', input=[
            {'role': 'user', 'content': 'calculate'},
            *[entry.model_dump(exclude_none=True) for entry in first.output],
            {'type': 'function_call_output', 'call_id': 'call_fixture', 'output': '2'}])
        self.assertEqual(final.output_text, 'hello')
        self.assertEqual(self.seen[-1]['messages'][-1]['role'], 'tool')
        self.assertEqual(self.seen[-1]['messages'][-1]['content'], '2')

    async def test_strict_sdk_stream_accumulation_and_incomplete(self):
        for mode in ('text', 'tool'):
            with self.subTest(mode=mode):
                self.config.responses_fragment_buffering = mode != 'tool'
                self.mode = mode
                async with self.sdk.responses.stream(model='budian', input='hi', parallel_tool_calls=False) as stream:
                    final = await stream.get_final_response()
                self.assertFalse(final.parallel_tool_calls)
                self.assertEqual(final.status, 'incomplete' if mode == 'length' else 'completed')
                if mode == 'tool':
                    self.assertEqual(final.output[0].arguments, '{"x":1}')
                else:
                    self.assertEqual(final.output_text, 'hello')
        # The pinned SDK's get_final_response() accepts completed only. Keep
        # the correct incomplete event rather than mislabel truncation success.
        self.mode = 'length'
        events = [v async for v in await self.sdk.responses.create(model='budian', input='hi', stream=True)]
        self.assertEqual(events[-1].type, 'response.incomplete')
        self.assertEqual(events[-1].response.incomplete_details.reason, 'max_output_tokens')
        self.assertEqual(events[-1].response.output[0].status, 'incomplete')
        final = await self.sdk.responses.create(model='budian', input='hi')
        self.assertEqual(final.output[0].status, 'incomplete')

    async def test_sdk_errors_and_stream_failure_are_explicit(self):
        wrong = self.sdk.with_options(api_key='wrong')
        with self.assertRaises(AuthenticationError):
            await wrong.chat.completions.create(model='budian', messages=[{'role': 'user', 'content': 'hi'}])
        self.mode = 'overload'
        with self.assertRaises(RateLimitError) as raised:
            await self.sdk.responses.create(model='budian', input='hi')
        self.assertGreaterEqual(int(raised.exception.response.headers['Retry-After']), 1)
        self.mode = 'broken'
        stream = await self.sdk.chat.completions.create(model='budian', messages=[{'role': 'user', 'content': 'hi'}], stream=True)
        with self.assertRaises(APIError):
            async for _ in stream:
                pass
        events = [v async for v in await self.sdk.responses.create(model='budian', input='hi', stream=True)]
        errors = [e for e in events if e.type == 'error']
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].code, '502')
        self.assertIsInstance(errors[0].message, str)
        self.assertNotIn('response.completed', [e.type for e in events])

    async def test_sdk_over_real_http_socket_and_partial_stream_close(self):
        closed = asyncio.Event()
        original = self.backend
        live_used = False
        class LiveBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"id":"chatcmpl_fixture","object":"chat.completion.chunk","created":0,"model":"budian","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}\n\n'
                await asyncio.Event().wait()
            async def aclose(self):
                closed.set()
        def live(request):
            nonlocal live_used
            if not live_used and request.url.path == '/v1/chat/completions' and json.loads(request.content).get('stream'):
                live_used = True
                return httpx.Response(200, stream=LiveBody(), headers={'Content-Type':'text/event-stream'})
            return original(request)
        self.app = create_app(self.config, 'private', httpx.MockTransport(live))
        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(self.app, access_log=False, log_level='critical', timeout_graceful_shutdown=1))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                        self.fail('server exited before binding')
                    await asyncio.sleep(.01)
            async with AsyncOpenAI(api_key='fixture-key', base_url=f'http://127.0.0.1:{port}/v1',
                                   max_retries=0, _strict_response_validation=True) as sdk:
                stream = await sdk.chat.completions.create(model='budian', messages=[{'role': 'user', 'content': 'hi'}], stream=True)
                async for chunk in stream:
                    self.assertEqual(chunk.choices[0].delta.content, 'hello')
                    break
                self.assertGreater(self.app.state.admission.reserved_tokens, 0)
                await stream.close()
                await asyncio.wait_for(closed.wait(), 2)
                async with asyncio.timeout(2):
                    while self.app.state.admission.reserved_tokens:
                        await asyncio.sleep(.01)
                result = await sdk.responses.create(model='budian', input='hi')
                self.assertEqual(result.output_text, 'hello')
                def sync_collect():
                    from openai import OpenAI
                    with OpenAI(api_key='fixture-key',base_url=f'http://127.0.0.1:{port}/v1',timeout=2,max_retries=0,
                                _strict_response_validation=True) as sync:
                        with sync.responses.stream(model='budian',input='hi') as events:
                            return final_response(events)
                self.mode='length'
                result=await asyncio.to_thread(sync_collect)
                self.assertEqual(result.status,'incomplete')
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)
            sock.close()

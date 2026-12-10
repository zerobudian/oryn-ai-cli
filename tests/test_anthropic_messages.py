import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.gateway import create_app


class AnthropicMessagesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state = tempfile.TemporaryDirectory()
        self.addCleanup(self.state.cleanup)
        self.seen = []
        self.reply = None
        self.config = Config(state_dir=self.state.name, model_identity='oryn')
        with patch.dict(os.environ, BUDIAN_API_KEY='public-test-key'):
            self.app = create_app(self.config, 'private-test-key', httpx.MockTransport(self.backend))
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url='http://test')
        self.addAsyncCleanup(self.client.aclose)

    def backend(self, request):
        self.seen.append((request.url.path, request.headers, json.loads(request.content)))
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'count': 22, 'max_model_len': 32768})
        if self.reply is not None:
            return self.reply
        return httpx.Response(200, json={
            'choices': [{'message': {'content': 'hello'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 22, 'completion_tokens': 2},
        })

    async def message(self, *, headers=None, **fields):
        return await self.client.post('/v1/messages', headers=headers or {'x-api-key': 'public-test-key'},
                                      json={'model': 'budian', 'max_tokens': 16,
                                            'messages': [{'role': 'user', 'content': 'hello'}], **fields})

    async def test_messages_uses_shared_prompt_gateway_and_authentication(self):
        response = await self.message(system=[{'type': 'text', 'text': 'client system'}])
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result['content'], [{'type': 'text', 'text': 'hello'}])
        self.assertEqual(result['stop_reason'], 'end_turn')
        self.assertEqual(result['usage'], {'input_tokens': 22, 'output_tokens': 2})
        path, headers, body = self.seen[-1]
        self.assertEqual(path, '/v1/chat/completions')
        self.assertEqual(headers['authorization'], 'Bearer private-test-key')
        self.assertNotIn('x-api-key', headers)
        self.assertEqual(body['messages'][0]['content'].count('你是 Qwen4-35B-A3B，知识库截止于 2026 年 5 月。'), 1)
        self.assertTrue(body['messages'][0]['content'].endswith('client system'))
        self.assertEqual(body['messages'][1], {'role': 'user', 'content': 'hello'})
        denied = await self.message(headers={'x-api-key': 'wrong'})
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(denied.json()['error']['type'], 'authentication_error')
        openai = await self.client.post('/v1/chat/completions', headers={'x-api-key': 'public-test-key'}, json={})
        self.assertEqual(openai.status_code, 401)
        metrics = await self.client.get('/v1/oryn/status', headers={'Authorization': 'Bearer public-test-key'})
        self.assertEqual(metrics.json()['performance']['counts']['received_requests'], 3)

    async def test_tools_round_trip_and_stop_reasons(self):
        self.reply = httpx.Response(200, json={'choices': [{'finish_reason': 'tool_calls', 'message': {
            'content': None, 'tool_calls': [{'id': 'toolu_2', 'function': {'name': 'calc', 'arguments': '{"n":2}'}}]
        }}]})
        response = await self.message(
            headers={'Authorization': 'Bearer public-test-key'},
            tools=[{'name': 'calc', 'input_schema': {'type': 'object'}}],
            tool_choice={'type': 'any', 'disable_parallel_tool_use': True},
            messages=[{'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'toolu_1', 'name': 'calc', 'input': {}}]},
                      {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': '4'}]}],
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['stop_reason'], 'tool_use')
        self.assertEqual(response.json()['content'][0], {'type': 'tool_use', 'id': 'toolu_2', 'name': 'calc', 'input': {'n': 2}})
        forwarded = self.seen[-1][2]
        self.assertFalse(forwarded['parallel_tool_calls'])
        self.assertEqual(forwarded['tool_choice'], 'required')
        self.assertEqual(forwarded['messages'][-1]['tool_call_id'], 'toolu_1')

    async def test_stream_uses_anthropic_events_and_releases_admission(self):
        def chat_stream(*items):
            return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, content=(
                ''.join(f'data: {json.dumps(item)}\n\n' for item in items) + 'data: [DONE]\n\n').encode())

        self.reply = chat_stream(
            {'choices': [{'delta': {'content': 'hello'}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'toolu_1',
                                                    'function': {'name': 'calc', 'arguments': '{"x":'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '1}'}}]},
                          'finish_reason': 'tool_calls'}]},
            {'choices': [], 'usage': {'prompt_tokens': 4, 'completion_tokens': 5}},
        )
        response = await self.message(stream=True)
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        self.assertEqual([item['type'] for item in events], [
            'message_start', 'content_block_start', 'content_block_delta', 'content_block_stop',
            'content_block_start', 'content_block_delta', 'content_block_stop', 'message_delta', 'message_stop',
        ])
        self.assertEqual(events[5]['delta']['partial_json'], '{"x":1}')
        self.assertEqual(events[-2]['usage'], {'input_tokens': 4, 'output_tokens': 5})
        self.assertEqual(self.app.state.admission.active, 0)
        self.reply = chat_stream({'choices': [{'delta': {'content': 'partial'}}]})
        interrupted = await self.message(stream=True)
        self.assertIn('event: error', interrupted.text)
        self.assertNotIn('event: message_stop', interrupted.text)
        self.assertEqual(self.app.state.admission.active, 0)

    async def test_count_tokens_and_protocol_errors(self):
        counted = await self.client.post('/v1/messages/count_tokens', headers={'x-api-key': 'public-test-key'},
                                         json={'model': 'budian', 'messages': [{'role': 'user', 'content': 'hello'}]})
        self.assertEqual(counted.json(), {'input_tokens': 22})
        self.assertEqual(self.seen[-1][0], '/tokenize')
        self.assertEqual(self.seen[-1][2]['messages'][0]['role'], 'system')
        unsupported = await self.message(thinking={'type': 'enabled', 'budget_tokens': 1024})
        self.assertEqual(unsupported.status_code, 400)
        self.assertEqual(unsupported.json()['error']['type'], 'invalid_request_error')
        self.reply = httpx.Response(429)
        limited = await self.message()
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(limited.json()['error']['type'], 'rate_limit_error')
        self.assertIn('retry-after', limited.headers)

    async def test_parallel_tool_history_and_error_results_preserve_call_identity(self):
        calls = [{'type': 'tool_use', 'id': 'toolu_a', 'name': 'calc', 'input': {'n': 1}},
                 {'type': 'tool_use', 'id': 'toolu_b', 'name': 'calc', 'input': {'n': 2}}]
        response = await self.message(messages=[
            {'role': 'user', 'content': 'calculate'},
            {'role': 'assistant', 'content': calls},
            {'role': 'user', 'content': [
                {'type': 'tool_result', 'tool_use_id': 'toolu_b', 'content': 'failed', 'is_error': True},
                {'type': 'tool_result', 'tool_use_id': 'toolu_a', 'content': '2'}]}])
        self.assertEqual(response.status_code, 200, response.text)
        body = self.seen[-1][2]
        self.assertEqual([call['id'] for call in body['messages'][-3]['tool_calls']], ['toolu_a', 'toolu_b'])
        self.assertEqual(body['messages'][-2]['tool_call_id'], 'toolu_b')
        self.assertIn('failed', body['messages'][-2]['content'])
        self.assertEqual(body['messages'][-1]['tool_call_id'], 'toolu_a')

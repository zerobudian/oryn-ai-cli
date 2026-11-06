import json
import os
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.gateway import create_app
from budian.responses import to_chat, from_chat, stream_from_chat


class ResponsesTests(unittest.IsolatedAsyncioTestCase):
    async def test_strict_mode_checks_original_responses_fields(self):
        seen = []
        def handler(request):
            if request.url.path == '/tokenize':
                return httpx.Response(404)
            seen.append(request)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        for mode in ("strict", "compatible"):
            with patch.dict(os.environ, {"BUDIAN_API_KEY": "test"}):
                app = create_app(Config(api_compatibility=mode), "private", httpx.MockTransport(handler))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                                         headers={"Authorization": "Bearer test"}) as client:
                result = await client.post("/v1/responses", json={"input": "hi", "unknown_sdk_field": True})
                self.assertEqual(result.status_code, 400 if mode == "strict" else 200)
                normal = await client.post("/v1/responses", json={"input": "hi", "max_output_tokens": 1})
                self.assertEqual(normal.status_code, 200)
        self.assertEqual(len(seen), 3)

    def test_history_and_tool_roundtrip(self):
        body = to_chat({"input": [{"type": "function_call", "call_id": "call_test", "name": "calc", "arguments": "{}"},
                                 {"type": "function_call_output", "call_id": "call_test", "output": {"result": 4}}],
                        "tools": [{"type": "function", "name": "calc", "parameters": {"type": "object"}}], "max_output_tokens": 100})
        self.assertEqual(body["messages"][1]["tool_call_id"], "call_test")
        self.assertEqual(body["max_tokens"], 100)
        result = from_chat({"choices": [{"message": {"tool_calls": [{"id": "call_test", "function": {"name": "calc", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}]}, "test")
        self.assertEqual(result["output"][0]["call_id"], "call_test")
        self.assertFalse(result["store"])
        with self.assertRaises(ValueError):
            to_chat({"input": "hi", "previous_response_id": "resp_old"})

    async def test_stream_events_and_fragmented_sse(self):
        async def chunks():
            events = [
                {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
            ]
            raw = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events) + b"data: [DONE]\n\n"
            for i in range(0, len(raw), 7):
                yield raw[i:i + 7]
        stream = b"".join([chunk async for chunk in stream_from_chat(chunks(), "test")]).decode()
        self.assertIn("event: response.output_text.delta", stream)
        self.assertIn("event: response.completed", stream)
        self.assertIn('"text": "hello"', stream)

    async def test_gateway_uses_same_chat_admission_and_local_gate_path(self):
        seen = []
        def handler(request):
            if request.url.path == '/tokenize':
                return httpx.Response(404)
            seen.append(request)
            return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
        with patch.dict(os.environ, {"BUDIAN_API_KEY": "test"}):
            app = create_app(Config(), "private", httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test"}) as client:
            result = await client.post("/v1/responses", json={"input": "hi", "store": True})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(seen[0].url.path, "/v1/chat/completions")
        self.assertEqual(result.json()["output"][0]["content"][0]["text"], "hello")
        self.assertFalse(result.json()["store"])

    async def test_stream_wrapper_keeps_cleanup_and_does_not_leak_capacity(self):
        def handler(request):
            content = b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})
        with patch.dict(os.environ, {"BUDIAN_API_KEY": "test"}):
            app = create_app(Config(max_num_seqs=1), "private", httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test"}) as client:
            for _ in range(2):
                result = await client.post("/v1/responses", json={"input": "hi", "stream": True})
                self.assertEqual(result.status_code, 200)
                self.assertIn("response.completed", result.text)

    async def test_malformed_upstream_messages_return_standard_502_and_release_capacity(self):
        malformed = ({"choices": [{"message": []}]}, {"choices": [{"message": {"content": {}}}]},
                     {"choices": [{"message": {"tool_calls": [None]}}]},
                     {"choices": [{"message": {}}], "usage": {"prompt_tokens_details": []}},
                     {"choices": [{"message": {}}], "usage": False},
                     *({"choices": [{"message": {}}], "usage": {"prompt_tokens": count}} for count in ("wrong", True, -1, 1.5)))
        for body in malformed:
            with patch.dict(os.environ, {"BUDIAN_API_KEY": "test"}):
                app = create_app(Config(max_num_seqs=1), "private", httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test"}) as client:
                for _ in range(2):
                    result = await client.post("/v1/responses", json={"input": "hi"})
                    self.assertEqual(result.status_code, 502)
                    self.assertEqual(result.json()["error"]["type"], "server_error")

    async def test_malformed_upstream_sse_reports_error_without_completed_event(self):
        for data in (b'[]', b'{"choices":[null]}', b'{"choices":[{"delta":[]}]}'):
            async def chunks():
                yield b'data: ' + data + b'\n\ndata: [DONE]\n\n'
            result = b''.join([part async for part in stream_from_chat(chunks(), "test")])
            self.assertIn(b'event: error', result)
            self.assertNotIn(b'event: response.completed', result)

    async def test_complete_final_sse_line_without_done_is_still_a_truncated_stream(self):
        async def chunks():
            yield b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n'
        result = b''.join([part async for part in stream_from_chat(chunks(), "test")])
        self.assertIn(b'event: response.output_text.delta', result)
        self.assertIn(b'event: error', result)
        self.assertNotIn(b'event: response.completed', result)

    async def test_null_tool_calls_are_compatible_in_regular_and_streamed_replies(self):
        body = {"choices": [{"message": {"content": "hi", "tool_calls": None}, "finish_reason": "stop"}]}
        self.assertEqual(from_chat(body, "test")["output"][0]["content"][0]["text"], "hi")
        async def chunks():
            yield b'data: {"choices":[{"delta":{"content":"hi","tool_calls":null},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        result = b''.join([part async for part in stream_from_chat(chunks(), "test")])
        self.assertIn(b'event: response.completed', result)
        self.assertNotIn(b'event: error', result)

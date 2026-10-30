import json
import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace
import asyncio

import httpx

from budian.benchmark import measure, sample_memory


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_memory_telemetry_is_not_recorded_as_zero_vram(self):
        for value in ('NaN', 'inf', '-1'):
            child = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(f'GPU-test, {value}\n'.encode(), b'')))
            peaks = {}
            with patch('budian.benchmark.asyncio.create_subprocess_exec', new=AsyncMock(return_value=child)):
                await sample_memory(asyncio.Event(), peaks)
            self.assertEqual(peaks, {})

    async def test_deep_upstream_json_is_a_failed_measurement(self):
        sse = 'data: ' + '[' * 2000 + '0' + ']' * 2000 + '\n\n'
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse))) as client:
            row = await measure(client, "http://test", "key", "test", {"messages": [], "input_tokens": 5}, 2)
        self.assertFalse(row['ok'])

    async def test_done_without_finish_reason_is_not_a_successful_measurement(self):
        events = [{"choices": [{"delta": {"content": "x"}}]},
                  {"usage": {"prompt_tokens": 5, "completion_tokens": 1}}]
        sse = "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse))) as client:
            row = await measure(client, "http://test", "key", "test", {"messages": [], "input_tokens": 5}, 2)
        self.assertFalse(row["ok"])

    async def test_truncated_stream_and_malformed_usage_are_failed_measurements(self):
        case = {"messages": [{"role": "user", "content": "test"}], "input_tokens": 5}
        for usage, terminator in (({"prompt_tokens": 5, "completion_tokens": 2}, False),
                                  ({"prompt_tokens": 5, "completion_tokens": -1}, True),
                                  ({"prompt_tokens": 5, "completion_tokens": True}, True),
                                  ({"prompt_tokens": 5, "completion_tokens": "2"}, True)):
            events = [{"choices": [{"delta": {"content": "hello"}}]}, {"usage": usage}]
            sse = "".join("data: " + json.dumps(e) + "\n\n" for e in events)
            if terminator:
                sse += "data: [DONE]\n\n"
            with self.subTest(usage=usage, terminator=terminator):
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse))) as client:
                    self.assertFalse((await measure(client, "http://test", "key", "budian", case, 2))["ok"])

    async def test_malformed_stream_event_does_not_abort_benchmark(self):
        case = {"messages": [{"role": "user", "content": "test"}], "input_tokens": 5}
        for event in ([], None, {"choices": [None]}, {"choices": [{"delta": "bad"}]}):
            with self.subTest(event=event):
                sse = "data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n"
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse))) as client:
                    self.assertFalse((await measure(client, "http://test", "key", "budian", case, 2))["ok"])

    async def test_sse_usage_required_and_prompt_count_verified(self):
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "hello"}}]},
            {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
        ]
        sse = "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse))) as client:
            case = {"messages": [{"role": "user", "content": "test"}], "input_tokens": 5}
            result = await measure(client, "http://test", "key", "budian", case, 2)
            self.assertTrue(result["ok"])
            self.assertEqual(result["output_tokens"], 2)
            self.assertGreaterEqual(result["ttft_s"], 0)
            case["input_tokens"] = 6
            self.assertFalse((await measure(client, "http://test", "key", "budian", case, 2))["ok"])

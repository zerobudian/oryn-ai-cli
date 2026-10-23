import json
import unittest

import httpx

from budian.benchmark import measure


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_sse_usage_required_and_prompt_count_verified(self):
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "hello"}}]},
            {"choices": [{"delta": {"content": " world"}}]},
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

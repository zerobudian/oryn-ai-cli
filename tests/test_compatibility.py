import json
import os
import unittest
from unittest.mock import patch

import httpx

from budian.compatibility import normalize
from budian.config import Config
from budian.gateway import create_app


class CompatibilityTests(unittest.IsolatedAsyncioTestCase):
    def test_unknown_optional_fields_are_ignored_and_strict_is_available(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "store": False, "metadata": {"sdk": "test"}, "unsupported_sdk_option": 1}
        result, changed = normalize(body, "/v1/chat/completions")
        self.assertTrue(changed)
        self.assertEqual(set(result), {"messages"})
        with self.assertRaises(ValueError):
            normalize(body, "/v1/chat/completions", "strict")

    def test_legacy_functions_and_missing_ids_are_normalized_consistently(self):
        body = {"functions": [{"name": "weather", "parameters": {"type": "object"}}],
                "function_call": {"name": "weather"}, "messages": [
                    {"role": "assistant", "content": None, "function_call": {"name": "weather", "arguments": {"city": "北京"}, "signature": "vendor-specific"}},
                    {"role": "function", "name": "weather", "content": {"temperature": 12}}]}
        result, _ = normalize(body, "/v1/chat/completions")
        self.assertEqual(result["tools"][0]["type"], "function")
        self.assertEqual(result["tool_choice"]["function"]["name"], "weather")
        assistant, tool = result["messages"]
        call = assistant["tool_calls"][0]
        self.assertEqual(call["id"], tool["tool_call_id"])
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "北京"})
        self.assertEqual(tool["role"], "tool")
        self.assertEqual(json.loads(tool["content"]), {"temperature": 12})
        self.assertNotIn("signature", str(result))

    def test_ambiguous_tool_results_are_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            normalize({"messages": [{"role": "assistant", "tool_calls": [
                {"function": {"name": "one", "arguments": "{}"}}, {"function": {"name": "two", "arguments": "{}"}}]},
                {"role": "tool", "content": "result"}]}, "/v1/chat/completions")

    def test_extra_body_cannot_override_engine_boundaries(self):
        for body in ({"cache_salt": "bad"}, {"extra_body": {"kv_transfer_params": {}}}):
            with self.assertRaises(ValueError):
                normalize(body, "/v1/chat/completions")
        result, _ = normalize({"prompt": "hi", "extra_body": {"top_k": 32, "unknown": 1}}, "/v1/completions")
        self.assertEqual(result, {"prompt": "hi", "top_k": 32})

    def test_token_alias_and_structured_output_aliases(self):
        body, _ = normalize({"max_output_tokens": 50, "max_completion_tokens": 40, "guided_json": {"type": "object"}}, "/v1/chat/completions")
        self.assertEqual(body["max_tokens"], 40)
        self.assertEqual(body["structured_outputs"], {"json": {"type": "object"}})

    async def test_default_gateway_accepts_sdk_extras_and_reports_normalization(self):
        captured = []
        def handler(request):
            if request.url.path == '/tokenize':
                return httpx.Response(404)
            captured.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": []})
        with patch.dict(os.environ, {"BUDIAN_API_KEY": "test"}):
            app = create_app(Config(), "private", httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test"}) as client:
            response = await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}],
                                                                         "metadata": {}, "store": False, "n": 2})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-budian-compatibility"], "normalized")
        self.assertEqual(captured[0]["n"], 2)
        self.assertNotIn("metadata", captured[0])

    async def test_multiple_outputs_consume_sequence_capacity(self):
        import asyncio
        entered, resume = asyncio.Event(), asyncio.Event()
        async def handler(request):
            entered.set()
            await resume.wait()
            return httpx.Response(200, json={})
        with patch.dict(os.environ, {"BUDIAN_API_KEY": "test"}):
            app = create_app(Config(max_num_seqs=2), "private", httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test"}) as client:
            body = {"messages": [{"role": "user", "content": "hi"}]}
            task = asyncio.create_task(client.post("/v1/chat/completions", json={**body, "n": 2}))
            await entered.wait()
            self.assertEqual((await client.post("/v1/chat/completions", json=body)).status_code, 429)
            resume.set()
            self.assertEqual((await task).status_code, 200)

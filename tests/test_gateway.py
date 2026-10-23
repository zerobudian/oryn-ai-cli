import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.gateway import create_app


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"BUDIAN_API_KEY": "test-key"})
        self.env.start()
        self.config = Config(state_dir=self.temp.name)
        self.seen = []
        async def handler(request):
            self.seen.append(request)
            if request.url.path == "/reset_prefix_cache":
                return httpx.Response(200, json={})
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

    async def test_zdr_does_not_write_content_or_prefix_namespace(self):
        self.assertEqual((await self.post()).status_code, 200)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])
        self.assertNotIn("cache_salt", json.loads(self.seen[0].content))
        self.assertEqual(self.seen[0].headers["authorization"], "Bearer private")

    async def test_auth_and_engine_field_rejection(self):
        r = await self.client.post("/v1/chat/completions", headers={"Authorization": "Bearer wrong"}, json={})
        self.assertEqual(r.status_code, 401)
        self.assertEqual((await self.post(cache_salt="steal")).status_code, 400)
        self.assertEqual((await self.post(n=2)).status_code, 400)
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
            return httpx.Response(200, json={})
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
        self.assertEqual(self.seen, [])

    async def test_safety_fails_closed_without_leaking_backend_key(self):
        self.config.safety_url = "http://127.0.0.1:9876/classify"
        seen = []
        async def handler(request):
            seen.append(request)
            return httpx.Response(200, json=["invalid verdict"])
        app = create_app(self.config, "private", httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            for _ in range(2):
                r = await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "test"}]})
                self.assertEqual(r.status_code, 403)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(x.url.path == "/classify" for x in seen))
        self.assertTrue(all(x.headers.get("authorization") != "Bearer private" for x in seen))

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

    async def test_content_logging_is_only_in_explicit_log_mode(self):
        self.config.retention = "logs_and_kv"
        app = create_app(self.config, "private", httpx.MockTransport(lambda request: httpx.Response(200, json={})))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Authorization": "Bearer test-key"}) as client:
            r = await client.post("/v1/chat/completions", json={"messages": [{"role":"user","content":"explicit log fixture"}]})
            self.assertEqual(r.status_code, 200)
        p = Path(self.temp.name) / "requests.jsonl"
        self.assertIn("explicit log fixture", p.read_text())
        self.assertEqual(p.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()

import asyncio
import threading
import unittest

import httpx
from fastapi import FastAPI, Request

from budian.config import Config
from budian.local_safety import IncompleteReview, LocalGate, LocalSafetyMiddleware, render_state


class FakeGate:
    def __init__(self, result=True, delay=0):
        self.result, self.delay, self.inputs = result, delay, []

    async def start(self): pass
    def close(self): pass
    async def decide(self, body):
        self.inputs.append(body)
        if self.delay:
            await asyncio.sleep(self.delay)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class LocalSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, gate, config=None):
        app = FastAPI()
        @app.post("/v1/chat/completions")
        async def infer(request: Request):
            return {"synthetic": True, "received": await request.json()}
        app.add_middleware(LocalSafetyMiddleware, config=config or Config(), gate=gate)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/v1/chat/completions", json={"messages": [{"role":"assistant","content":"context"}, {"role":"user","content":"latest"}]})

    async def test_local_allow_replays_body_intact(self):
        gate = FakeGate()
        r = await self.invoke(gate)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["x-budian-safety"], "allow")
        self.assertEqual(r.json()["received"], gate.inputs[0])

    async def test_explicit_deny_is_enforced(self):
        self.assertEqual((await self.invoke(FakeGate(False))).status_code, 403)

    async def test_timeout_and_incomplete_pass_by_default(self):
        for reason in (TimeoutError(), IncompleteReview("full state not assessed")):
            r = await self.invoke(FakeGate(reason))
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["x-budian-safety"], "incomplete-allow")

    async def test_reject_timeout_is_optional_and_errors_do_not_pass(self):
        self.assertEqual((await self.invoke(FakeGate(TimeoutError()), Config(safety_timeout_action="reject"))).status_code, 504)
        self.assertEqual((await self.invoke(FakeGate(ValueError("bad model response")))).status_code, 503)

    async def test_bounded_worker_keeps_slot_until_native_call_finishes(self):
        unblock = threading.Event()
        calls = []
        class SlowAdapter:
            def __init__(self, config): pass
            def decide(self, body, deadline):
                calls.append(body)
                unblock.wait(1)
                return False  # A late deny must not reverse already allowed inference.
        gate = LocalGate(Config(safety_timeout_seconds=0.01), factory=SlowAdapter)
        await gate.start()
        try:
            self.assertEqual((await asyncio.wait_for(self.invoke(gate), timeout=1)).status_code, 200)
            self.assertEqual((await asyncio.wait_for(self.invoke(gate), timeout=1)).status_code, 200)
            self.assertEqual(len(calls), 1)
        finally:
            unblock.set()
            await asyncio.sleep(0.02)
            gate.close()

    async def test_text_state_keeps_roles_and_refuses_unseen_images(self):
        text = render_state({"messages": [{"role":"assistant","content":"context"},{"role":"user","content":"latest"}]})
        self.assertIn("assistant", text)
        self.assertIn("latest", text)
        with self.assertRaises(IncompleteReview):
            render_state({"messages": [{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:..."}}]}]})

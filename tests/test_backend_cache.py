"""Cache-only backend routing; actual pinned handler bodies run in the audit tool."""
import os
import types
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from budian.backend_cache import BackendCacheMiddleware
from budian.config import Config
from budian.runtime import command


class BackendCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_private_auth_parameters_and_no_developer_rpc_routes(self):
        handler = types.SimpleNamespace(
            reset_prefix_cache=AsyncMock(return_value=JSONResponse({"success": False})),
            reset_mm_cache=AsyncMock(return_value=Response(status_code=200)),
            reset_encoder_cache=AsyncMock(return_value=Response(status_code=200)))
        parent = types.ModuleType("vllm.entrypoints.serve.dev.cache")
        parent.api_router = handler
        app = FastAPI()
        app.add_middleware(BackendCacheMiddleware)
        with patch.dict(os.environ, {"VLLM_API_KEY": "backend-private"}), patch.dict(
                "sys.modules", {parent.__name__: parent}):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://backend") as client:
                for headers in ({}, {"Authorization": "Bearer public-key"}):
                    self.assertEqual((await client.post("/reset_prefix_cache", headers=headers)).status_code, 401)
                handler.reset_prefix_cache.assert_not_awaited()
                client.headers["Authorization"] = "Bearer backend-private"
                self.assertEqual((await client.get("/reset_prefix_cache")).status_code, 405)
                for query in ("reset_running_requests=true", "reset_external=1", "reset_external=true&reset_external=false"):
                    self.assertEqual((await client.post("/reset_prefix_cache?" + query)).status_code, 400)
                result = await client.post("/reset_prefix_cache?reset_external=true")
                self.assertEqual(result.json(), {"success": False})
                self.assertEqual(handler.reset_prefix_cache.call_args.kwargs,
                                 {"reset_running_requests": False, "reset_external": True})
                await client.post("/reset_prefix_cache")
                self.assertFalse(handler.reset_prefix_cache.call_args.kwargs["reset_external"])
                for path in ("/reset_mm_cache", "/reset_encoder_cache"):
                    self.assertEqual((await client.post(path)).status_code, 200)
                    self.assertEqual((await client.post(path + "?reset_external=true")).status_code, 400)
                for path in ("/collective_rpc", "/sleep", "/server_info"):
                    self.assertEqual((await client.post(path)).status_code, 404)

    def test_server_installs_cache_bridge_only_when_needed(self):
        for enabled, vision, expected in ((False, False, False), (False, True, True), (True, False, True)):
            config = Config(kv_retention_enabled=enabled, vision_enabled=vision)
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual("budian.backend_cache.BackendCacheMiddleware" in argv, expected)
            self.assertNotIn("budian.local_safety.LocalSafetyMiddleware", argv)
        config=Config(retention='data_retention',safety_backend='decider_08')
        self.assertIn('budian.local_safety.LocalSafetyMiddleware', command(config,{}, {'options':{},'selected_gpus':[]}))

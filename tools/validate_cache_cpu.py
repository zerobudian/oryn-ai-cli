"""Run exact pinned vLLM cache handler bodies through the backend and gateway.

The engine is synthetic: this checks route/auth/reset contracts, not KV tensors.
"""
import argparse
import ast
import asyncio
import json
import logging
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, Response

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.backend_cache import BackendCacheMiddleware
from budian.config import Config
from budian.gateway import create_app


async def validate(root):
    source = root / "vllm/entrypoints/serve/dev/cache/api_router.py"
    names = {"engine_client", "reset_prefix_cache", "reset_mm_cache", "reset_encoder_cache"}
    nodes = [n for n in ast.parse(source.read_text()).body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError("pinned cache handlers missing")
    for node in nodes:
        node.decorator_list = []
    module = types.ModuleType("vllm.entrypoints.serve.dev.cache.api_router")
    module.__dict__.update(Request=Request, Query=Query, EngineClient=object,
                           JSONResponse=JSONResponse, Response=Response,
                           logger=logging.getLogger("oryn-cache-cpu-audit"))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), module.__dict__)
    parent = types.ModuleType("vllm.entrypoints.serve.dev.cache")
    parent.api_router = module

    class Engine:
        success = True
        calls = []

        async def reset_prefix_cache(self, running, external):
            self.calls.append((running, external))
            return self.success

        async def reset_mm_cache(self):
            self.calls.append("mm")

        async def reset_encoder_cache(self):
            self.calls.append("encoder")

    engine = Engine()
    backend = FastAPI()
    backend.state.engine_client = engine
    backend.add_middleware(BackendCacheMiddleware)
    forwarded = []

    @backend.post("/v1/chat/completions")
    async def completion(request: Request):
        forwarded.append(await request.json())
        return {"choices": [{"message": {"content": "synthetic"}}]}

    with patch.dict(os.environ, {"VLLM_API_KEY": "private", "BUDIAN_API_KEY": "public"}), patch.dict(
            sys.modules, {parent.__name__: parent}):
        transport = httpx.ASGITransport(app=backend)
        async with httpx.AsyncClient(transport=transport, base_url="http://backend") as client:
            if (await client.post("/reset_prefix_cache")).status_code != 401:
                raise AssertionError("cache endpoint is not private")
            client.headers["Authorization"] = "Bearer private"
            for route in ("/reset_mm_cache", "/reset_encoder_cache"):
                if (await client.post(route)).status_code != 200:
                    raise AssertionError("multimodal reset not registered")
        now = [0.]
        config = Config(retention="kv", cache_ttl_seconds=1)
        gateway = create_app(config, "private", transport, clock=lambda: now[0])
        async with gateway.router.lifespan_context(gateway), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway), base_url="http://gateway",
                headers={"Authorization": "Bearer public", "X-Budian-Session": "same"}) as client:
            body = {"messages": [{"role": "user", "content": "synthetic"}]}
            if (await client.post("/v1/chat/completions", json=body)).status_code != 200:
                raise AssertionError("first request failed")
            salt = forwarded[-1]["cache_salt"]
            now[0] = 2.
            engine.success = False
            for _ in range(2):
                if (await client.post("/v1/chat/completions", json=body)).status_code != 503:
                    raise AssertionError("failed native reset did not keep admission closed")
            engine.success = True
            if (await client.post("/v1/chat/completions", json=body)).status_code != 200:
                raise AssertionError("successful native reset did not reopen admission")
            if forwarded[-1]["cache_salt"] == salt:
                raise AssertionError("successful full reset did not rotate namespace")
        async with httpx.AsyncClient(transport=transport, base_url="http://backend",
                                    headers={"Authorization": "Bearer private"}) as client:
            if (await client.post("/reset_prefix_cache?reset_external=true")).json() != {"success": True}:
                raise AssertionError("external cache reset failed")
        if engine.calls != ["mm", "encoder", (False, False), (False, False), (False, False), (False, True)]:
            raise AssertionError("unexpected upstream engine arguments")
    return {"status": "passed", "handler_source": str(source), "checks": [
        "private cache-only route and native multimodal handlers",
        "native false response keeps gateway expired and retries",
        "native success rotates namespace and external reset preserves arguments"],
        "scope": "exact upstream handler function bodies; synthetic engine, no CUDA or KV transfer"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = asyncio.run(validate(Path(args.upstream)))
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

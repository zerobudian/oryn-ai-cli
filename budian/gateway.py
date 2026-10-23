"""Authenticated admission control and retention boundary in front of loopback vLLM."""
import asyncio
import base64
import binascii
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect


class ManagedStreamingResponse(StreamingResponse):
    """Response owns the upstream even if the body iterator never starts."""
    def __init__(self, *args, cleanup, **kwargs):
        super().__init__(*args, **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await asyncio.shield(self.cleanup())


def error(message, status, kind="invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": kind, "param": None, "code": str(status)}},
                        status_code=status, headers={"Retry-After": "1"} if status == 429 else None)


def create_app(config, backend_key, transport=None, clock=time.monotonic):
    active = 0
    epoch = clock()
    lock = asyncio.Lock()
    salt_secret = secrets.token_bytes(32)
    public_key = os.environ.get(config.api_key_env)
    if not public_key:
        raise ValueError(f"missing {config.api_key_env}")
    client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{config.backend_port}",
                               headers={"Authorization": f"Bearer {backend_key}"},
                               timeout=config.request_timeout_seconds, transport=transport, trust_env=False)
    caching = config.retention != "zdr"

    async def reset():
        nonlocal epoch
        response = await client.post("/reset_prefix_cache", timeout=config.cache_reset_timeout_seconds)
        response.raise_for_status()
        epoch = clock()

    async def sweep():
        while True:
            await asyncio.sleep(min(5, config.cache_ttl_seconds))
            async with lock:
                if caching and active == 0 and clock() - epoch >= config.cache_ttl_seconds:
                    try:
                        await reset()
                    except httpx.HTTPError:
                        pass  # Expired admission stays closed until a reset succeeds.

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(sweep())
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            await client.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health():
        try:
            r = await client.get("/health", timeout=5)
            return JSONResponse({"ready": r.status_code == 200}, status_code=200 if r.status_code == 200 else 503)
        except httpx.HTTPError:
            return error("backend unavailable", 503, "server_error")

    def authorized(request):
        return hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                   f"Bearer {public_key}".encode())

    @app.get("/v1/models")
    async def models(request: Request):
        if not authorized(request):
            return error("invalid API key", 401, "authentication_error")
        return {"object": "list", "data": [{"id": config.served_model_name, "object": "model", "owned_by": "budian"}]}

    async def release():
        nonlocal active
        async with lock:
            active -= 1

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def completion(request: Request):
        nonlocal active
        if not authorized(request):
            return error("invalid API key", 401, "authentication_error")
        data = bytearray()
        try:
            async for chunk in request.stream():
                data.extend(chunk)
                if len(data) > config.max_body_bytes:
                    return error("request too large", 413)
        except ClientDisconnect:
            return error("client disconnected", 400)
        try:
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ValueError()
        except (ValueError, UnicodeError):
            return error("invalid JSON object", 400)
        if body.get("model", config.served_model_name) != config.served_model_name:
            return error("unknown model", 404)
        if type(body.get("stream", False)) is not bool:
            return error("stream must be boolean", 400)
        if any(type(body.get(k, 1)) is not int or body.get(k, 1) != 1 for k in ("n", "best_of")):
            return error("only n=1 and best_of=1 are supported by admission accounting", 400)
        for name, low, high in (("temperature", 0, 2), ("top_p", 0, 1), ("presence_penalty", -2, 2), ("frequency_penalty", -2, 2)):
            if name in body:
                value = body[name]
                if type(value) not in {int, float} or not math.isfinite(value) or not low <= value <= high or (name == "top_p" and value == 0):
                    return error(f"invalid {name}", 400)
        for name in ("max_tokens", "max_completion_tokens"):
            if name in body and (type(body[name]) is not int or not 1 <= body[name] <= config.max_output_tokens):
                return error(f"{name} exceeds configured range", 400)
        if "max_tokens" in body and "max_completion_tokens" in body:
            return error("supply only one output token limit", 400)
        if request.url.path.endswith("/chat/completions"):
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or any(not isinstance(m, dict) for m in messages):
                return error("messages must be a nonempty array of objects", 400)
            for message in messages:
                if message.get("role") not in {"system", "developer", "user", "assistant", "tool", "function"}:
                    return error("invalid message role", 400)
                content = message.get("content")
                if content is not None and not isinstance(content, (str, list)):
                    return error("invalid message content", 400)
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            return error("invalid content part", 400)
                        if part.get("type") not in {"text", "image_url"}:
                            return error("unsupported content part", 400)
                        if part.get("type") == "text" and not isinstance(part.get("text"), str):
                            return error("invalid text content", 400)
                        if part.get("type") == "image_url":
                            image = part.get("image_url", {})
                            url = image.get("url", "") if isinstance(image, dict) else ""
                            if not config.vision_enabled:
                                return error("vision is not validated for this checkpoint", 400)
                            if not isinstance(url, str) or not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")):
                                return error("images must be inline Base64 PNG/JPEG/WebP", 400)
                            try:
                                if not base64.b64decode(url.split(",", 1)[1], validate=True):
                                    raise ValueError()
                            except (ValueError, binascii.Error):
                                return error("invalid image Base64", 400)
        elif not isinstance(body.get("prompt"), str):
            return error("completion prompt must be a single string", 400)
        # No client control over cache namespace, routing or engine-only extensions.
        allowed = {"model", "messages", "prompt", "stream", "stream_options", "temperature", "top_p", "max_tokens",
                   "max_completion_tokens", "stop", "seed", "presence_penalty", "frequency_penalty", "tools", "tool_choice",
                   "parallel_tool_calls", "response_format", "logprobs", "top_logprobs", "n", "best_of"}
        if set(body) - allowed:
            return error("unsupported request fields", 400)
        body.setdefault("model", config.served_model_name)
        body.setdefault("temperature", config.temperature)
        body.setdefault("top_p", config.top_p)
        if not {"max_tokens", "max_completion_tokens"} & body.keys():
            body["max_tokens"] = config.max_output_tokens
        if caching:
            # Session IDs are namespaces within the authenticated deployment, not identities.
            # Without a session header, each request is isolated and cannot reuse another request's cache.
            session = request.headers.get("x-budian-session", secrets.token_hex(32))
            if len(session) > 256:
                return error("session header too long", 400)
            body["cache_salt"] = hmac.new(salt_secret, session.encode(), hashlib.sha256).hexdigest()
        if lock.locked():
            return error("cache maintenance in progress", 429, "rate_limit_error")
        async with lock:
            if active >= config.max_num_seqs:
                return error("concurrency limit reached", 429, "rate_limit_error")
            if caching and clock() - epoch >= config.cache_ttl_seconds:
                if active:
                    return error("cache expiry is draining active requests", 429, "rate_limit_error")
                try:
                    await reset()
                except httpx.HTTPError:
                    return error("cache reset unavailable", 503, "server_error")
            active += 1
        upstream = None
        handed_off = False
        finalized = False
        async def finalize():
            nonlocal finalized
            if finalized:
                return
            finalized = True
            try:
                if upstream is not None:
                    await upstream.aclose()
            finally:
                await release()
        try:
            if config.safety_url:
                # Sidecar receives full conversation; it must implement its own no-retention policy.
                verdict = await client.post(config.safety_url, json={"messages": body.get("messages"), "prompt": body.get("prompt")},
                                            headers={"Authorization": ""}, timeout=config.safety_timeout_seconds)
                verdict_body = verdict.json() if verdict.status_code == 200 else {}
                if not isinstance(verdict_body, dict) or verdict_body.get("allow") is not True:
                    return error("request rejected by safety classifier", 403)
            if config.retention == "logs_and_kv":
                path = Path(config.state_dir) / "requests.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a") as f:
                    f.write(json.dumps({"time": time.time(), "request": body}, ensure_ascii=False) + "\n")
            upstream = await client.send(client.build_request("POST", request.url.path, json=body), stream=True)
            if upstream.status_code >= 400:
                code = upstream.status_code if upstream.status_code in {400, 404, 413, 429, 503} else 502
                return error("backend rejected request", code, "server_error" if code >= 500 else "invalid_request_error")
            if body.get("stream"):
                async def chunks():
                    try:
                        async for chunk in upstream.aiter_bytes():
                            yield chunk
                    except httpx.HTTPError:
                        yield b'data: {"error":{"message":"upstream stream interrupted","type":"server_error","code":"502"}}\n\ndata: [DONE]\n\n'
                handed_off = True
                return ManagedStreamingResponse(chunks(), cleanup=finalize, media_type="text/event-stream", headers={"Cache-Control": "no-store"})
            content = await upstream.aread()
            return Response(content, media_type="application/json", headers={"Cache-Control": "no-store"})
        except httpx.TimeoutException:
            return error("backend or classifier timed out", 504, "server_error")
        except (httpx.HTTPError, ValueError, OSError):
            return error("backend or classifier unavailable", 503, "server_error")
        finally:
            if not handed_off:
                await asyncio.shield(finalize())

    return app

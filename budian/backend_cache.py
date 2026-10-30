"""Authenticated cache-only bridge to upstream handlers on the loopback backend.

Pinned vLLM registers these handlers only in server development mode. Keep that
mode disabled: it also exposes unrelated RPC and administrative operations.
"""
import hmac
import os

from starlette.requests import Request

from .gateway import error


class BackendCacheMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        routes = {"/reset_prefix_cache", "/reset_mm_cache", "/reset_encoder_cache"}
        if scope["type"] != "http" or scope.get("path") not in routes:
            await self.app(scope, receive, send)
            return
        key = os.environ.get("VLLM_API_KEY")
        authorization = dict(scope.get("headers", [])).get(b"authorization", b"")
        if not key or not hmac.compare_digest(authorization, ("Bearer " + key).encode()):
            await error("invalid backend API key", 401, "authentication_error")(scope, receive, send)
            return
        if scope.get("method") != "POST":
            await error("cache maintenance requires POST", 405)(scope, receive, send)
            return
        request = Request(scope, receive)
        query = request.query_params
        if (set(query) - {"reset_external"} or
                (query and scope["path"] != "/reset_prefix_cache") or
                len(query.getlist("reset_external")) > 1 or
                query.get("reset_external", "false") not in {"true", "false"}):
            await error("invalid cache maintenance parameters", 400)(scope, receive, send)
            return
        # Reuse the exact upstream reset/response semantics. Never permit a
        # caller to cancel running requests or reach the development RPC router.
        from vllm.entrypoints.serve.dev.cache import api_router
        if scope["path"] == "/reset_prefix_cache":
            response = await api_router.reset_prefix_cache(
                request, reset_running_requests=False,
                reset_external=query.get("reset_external") == "true")
        elif scope["path"] == "/reset_mm_cache":
            response = await api_router.reset_mm_cache(request)
        else:
            response = await api_router.reset_encoder_cache(request)
        await response(scope, receive, send)

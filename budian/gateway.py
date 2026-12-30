"""Authenticated admission control and retention boundary in front of loopback vLLM."""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import math
import os
import re
from pathlib import Path
import secrets
import stat
import time
import subprocess
import threading

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect
from .compatibility import normalize, FIELDS
from .responses import to_chat, from_chat, stream_from_chat
from .host_kv import runtime_pressure, CacheCycles
from .vision import validate_inline, ImageInputError, update_ascii
from .video import VideoBatch, VideoInputError, part_fps
from .admission import Admission, AdmissionError, metric_values
from .request_budget import backend_token_count, estimated_prompt, prompt_budget, StreamTiming, SSEGate
from .performance import PerformanceStats, usage_counts, append_snapshot, RequestCounter
from .backends import selected, memory_kv_enabled
from .constitutional_prompt import render_system_prompt
from .session_kv import SESSION_KEY
from . import anthropic_messages as anthropic


def append_request_log(directory, body, lock):
    """Write one retained request without interleaving concurrent log records."""
    # The gateway adds engine-only cache namespace and session metadata after
    # validating the client payload. Retained requests must not persist those
    # internal identifiers or the plaintext session header.
    logged_body = {key: value for key, value in body.items()
                   if key not in ('cache_salt', 'kv_transfer_params')}
    with lock:
        path = Path(directory) / "requests.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("request log must be a regular file")
            os.fchmod(fd, 0o600)
            f = os.fdopen(fd, "a")
            fd = None
            with f:
                f.write(json.dumps({"time": time.time(), "request": logged_body}, ensure_ascii=False) + "\n")
        finally:
            if fd is not None:
                os.close(fd)


class ManagedStreamingResponse(StreamingResponse):
    """Response owns the upstream even if the body iterator never starts."""
    def __init__(self, *args, cleanup, **kwargs):
        super().__init__(*args, **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            async def finish():
                try:
                    close = getattr(self.body_iterator, 'aclose', None)
                    if close is not None:
                        await close()
                finally:
                    await self.cleanup()
            # Retain ownership even if another disconnect cancels the caller.
            self.cleanup_task = asyncio.create_task(finish())
            await asyncio.shield(self.cleanup_task)


def error(message, status, kind="invalid_request_error", *, retry_after=1, code=None):
    return JSONResponse({"error": {"message": message, "type": kind, "param": None, "code": code or str(status)}},
                        status_code=status, headers={"Retry-After": str(retry_after)} if status == 429 else None)


def anthropic_error(message, status, headers=None):
    retry_after = headers.get('retry-after') if headers else None
    return JSONResponse(anthropic.error_body(status, message), status_code=status,
                        headers={'Retry-After': retry_after} if retry_after is not None else None)


def request_authorized(headers, key, *, anthropic_path=False):
    authorization = next((value for name, value in headers if name.lower() == b'authorization'), None)
    if authorization is not None:
        return hmac.compare_digest(authorization, b'Bearer ' + key)
    return anthropic_path and hmac.compare_digest(
        next((value for name, value in headers if name.lower() == b'x-api-key'), b''), key)


class IngressLimit:
    """Bound body readers and slow response writers before allocating payloads."""
    def __init__(self, app, *, limit, key, state, reject, timeout):
        self.app, self.limit, self.key, self.reject = app, limit, key.encode(), reject
        self.active = 0
        self.timeout = timeout
        state.ingress = self

    async def __call__(self, scope, receive, send):
        paths = {'/v1/chat/completions', '/v1/completions', '/v1/responses'} | anthropic.ANTHROPIC_PATHS
        path = scope.get('path')
        if scope['type'] != 'http' or scope.get('method') != 'POST' or path not in paths:
            await self.app(scope, receive, send)
            return
        anthropic_path = path in anthropic.ANTHROPIC_PATHS
        headers = scope.get('headers', [])
        if not request_authorized(headers, self.key, anthropic_path=anthropic_path):
            response = anthropic_error('invalid API key', 401) if anthropic_path else error('invalid API key', 401, 'authentication_error')
            await response(scope, receive, send)
            return
        # No await between checking/incrementing: one event loop per gateway.
        if self.active >= self.limit:
            response = self.reject()
            if anthropic_path:
                response = anthropic_error('request ingress capacity reached', 429, response.headers)
            await response(scope, receive, send)
            return
        self.active += 1
        deadline = time.monotonic() + self.timeout
        async def bounded_send(message):
            # Permit a small terminal-error write window, but never let an
            # unresponsive reader retain an ingress slot indefinitely.
            async with asyncio.timeout(max(.1, deadline - time.monotonic())):
                await send(message)
        try:
            await self.app(scope, receive, bounded_send)
        finally:
            self.active -= 1


def invalid_constant(value):
    raise ValueError("nonfinite JSON constant")


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number exceeds finite floating point range")
    return result


def validate_unicode(value):
    """JSON escape syntax can encode lone surrogates that HTTP JSON cannot send."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            item.encode("utf-8")
        elif isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def inject_system_prompt(messages, prompt):
    """Place server text before client system instructions without dropping them."""
    first = messages[0]
    if first.get('role') == 'system':
        content = first.get('content')
        if isinstance(content, str):
            first['content'] = prompt + ('\n\n' + content if content else '')
            return
        if isinstance(content, list):
            content.insert(0, {'type': 'text', 'text': prompt})
            return
    messages.insert(0, {'role': 'system', 'content': prompt})


def cache_pressure(metrics, threshold):
    """Read upstream pool utilization, not nvidia-smi allocator reservations."""
    values = []
    for line in metrics.splitlines():
        match = re.match(r"^vllm:(?:kv_cache_usage_perc|gpu_cache_usage_perc)(?:\{.*\})?\s+(\S+)(?:\s|$)", line)
        if match:
            try:
                value = float(match[1])
                if math.isfinite(value) and 0 <= value <= 1:
                    values.append(value)
            except ValueError:
                pass
    return any(v >= threshold for v in values)


def create_app(config, backend_key, transport=None, clock=time.monotonic, service_profile=None, runtime_status=None):
    active = 0
    static_requests = 0
    epoch = clock()
    pressure_pending = False
    mm_dirty = False
    mm_used = False
    lock = asyncio.Lock()
    admission = Admission(config, clock())
    performance = PerformanceStats(time.monotonic())
    waiters = {}
    preparing = 0
    last_pressure_clear = float('-inf')
    cache_counts = {'resets': 0, 'failed_resets': 0}
    pending_cleanups = set()
    request_log_lock = threading.Lock()
    maintenance_failed = False
    salt_secret = secrets.token_bytes(32)
    public_key = os.environ.get(config.api_key_env)
    if not public_key:
        raise ValueError(f"missing {config.api_key_env}")
    client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{config.backend_port}",
                               headers={"Authorization": f"Bearer {backend_key}"},
                               timeout=config.request_timeout_seconds, transport=transport, trust_env=False)
    caching = memory_kv_enabled(config)
    image_retention = config.retention in {'data_retention', 'logs_and_kv'}
    resources_blocked = config.cpu_kv_cache_gib != 0
    resource_signal = 'unavailable' if config.adaptive_admission else 'disabled'
    cycles = CacheCycles(epoch, config.gpu_kv_cycle_seconds, config.host_kv_cycle_seconds) if resources_blocked else None

    def notify():
        # A successful start wakes the next eligible ticket. Avoid making
        # every queued request contend for the lock on every release.
        if maintenance_failed:
            for event in waiters.values():
                event.set()
        elif waiters and not resources_blocked:
            candidate = admission.choose(clock())
            if candidate is not None and candidate.number in waiters:
                waiters[candidate.number].set()

    async def owned_cleanup(awaitable):
        nonlocal maintenance_failed
        task = asyncio.create_task(awaitable)
        pending_cleanups.add(task)
        def finished(done):
            nonlocal maintenance_failed
            pending_cleanups.discard(done)
            if done.cancelled() or done.exception() is not None:
                maintenance_failed = True
                cache_counts['cleanup_failures'] = cache_counts.get('cleanup_failures', 0) + 1
            notify()
        task.add_done_callback(finished)
        await asyncio.shield(task)

    def cleanup_scope():
        if cycles is not None:
            return cycles.due(clock(), pressure_pending)
        return 'all' if pressure_pending or clock() - epoch >= config.cache_ttl_seconds else None

    async def clear_multimodal():
        nonlocal mm_dirty, mm_used
        if config.vision_enabled:
            for route in ("/reset_mm_cache", "/reset_encoder_cache"):
                response = await client.post(route, timeout=config.cache_reset_timeout_seconds)
                response.raise_for_status()
        mm_dirty = False
        mm_used = False

    async def probe_resources():
        nonlocal pressure_pending, resources_blocked, resource_signal
        required = config.cpu_kv_cache_gib != 0
        if required or config.adaptive_admission and selected(config) == 'vllm':
            try:
                resources_blocked = await asyncio.to_thread(runtime_pressure, config)
                resource_signal = 'pressured' if resources_blocked else 'available'
            except (OSError, ValueError, subprocess.SubprocessError):
                resource_signal = 'unavailable_hold_previous'
                if required:
                    resources_blocked = True
            if resources_blocked:
                if clock() - last_pressure_clear >= max(30, config.admission_cooldown_seconds):
                    pressure_pending = True

    async def reset(scope='all'):
        try:
            await perform_reset(scope)
        except httpx.HTTPError:
            cache_counts['failed_resets'] += 1
            raise

    async def perform_reset(scope='all'):
        nonlocal epoch, salt_secret, pressure_pending, last_pressure_clear
        route = '/reset_prefix_cache?reset_external=true' if cycles is not None and scope == 'all' else '/reset_prefix_cache'
        response = await client.post(route, timeout=config.cache_reset_timeout_seconds)
        response.raise_for_status()
        try:
            result = response.json()
        except ValueError as exc:
            raise httpx.HTTPError("invalid prefix reset response") from exc
        if not isinstance(result, dict) or result.get("success") is not True:
            raise httpx.HTTPError("prefix reset did not release all blocks")
        await clear_multimodal()
        # New salts make expired state unreachable even if an upstream cache
        # family is not covered by reset_prefix_cache.
        if scope == 'all':
            salt_secret = secrets.token_bytes(32)
        if cycles is not None:
            cycles.complete(scope, clock())
        pressure_pending = False
        epoch = clock()
        last_pressure_clear = epoch
        cache_counts['resets'] += 1

    async def sweep():
        nonlocal pressure_pending, last_pressure_clear
        while True:
            await asyncio.sleep(min(5, config.cache_ttl_seconds))
            await probe_resources()
            if caching or config.adaptive_admission or config.dashboard_port is not None or config.performance_log_interval_seconds:
                try:
                    async with client.stream('GET', '/metrics', timeout=2) as metrics:
                        data = bytearray()
                        if metrics.status_code == 200:
                            async for chunk in metrics.aiter_bytes():
                                data.extend(chunk)
                                if len(data) > 1024 * 1024:
                                    raise ValueError('metrics response exceeds limit')
                            text = data.decode('utf-8')
                            values = metric_values(text)
                            async with lock:
                                admission.observe(values, clock(), resources_blocked)
                                performance.native_throughput.observe(text, time.monotonic())
                                # Repeated high samples must not continually wipe hot prefixes.
                                high = caching and cache_pressure(text, config.cache_pressure_threshold)
                                if high and config.adaptive_admission:
                                    cache_counts['native_lru_pressure_samples'] = cache_counts.get('native_lru_pressure_samples', 0) + 1
                                if (high and not config.adaptive_admission and
                                        clock() - last_pressure_clear >= max(30, config.admission_cooldown_seconds)):
                                    pressure_pending = True
                                    last_pressure_clear = clock()
                                notify()
                        else:
                            performance.native_throughput.unavailable()
                            async with lock:
                                admission.invalidate_mtp()
                except (httpx.HTTPError, ValueError, UnicodeError):
                    performance.native_throughput.unavailable()
                    async with lock:
                        admission.invalidate_mtp()
                    # Native vLLM eviction remains authoritative when metrics are unavailable.
            async with lock:
                if resources_blocked:
                    admission.observe({}, clock(), resource_pressure=True, metrics_available=False)
                if active == 0 and mm_dirty:
                    try:
                        await clear_multimodal()
                    except httpx.HTTPError:
                        pass
                scope = cleanup_scope()
                if caching and active == 0 and scope:
                    try:
                        await reset(scope)
                    except httpx.HTTPError:
                        pass  # Expired admission stays closed until a reset succeeds.
                notify()

    @asynccontextmanager
    async def lifespan(app):
        task = None
        statistics_task = None
        async def save_statistics():
            snapshot = performance.snapshot(time.monotonic())
            write = asyncio.create_task(asyncio.to_thread(append_snapshot, config.state_dir, snapshot))
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                # Keep ownership until the file write has ended, so the final
                # flush cannot race a detached rotation in a cancelled thread.
                await asyncio.gather(write, return_exceptions=True)
                raise
            except (OSError, ValueError):
                performance.counts['log_write_failures'] += 1
        async def statistics_loop():
            while True:
                await asyncio.sleep(config.performance_log_interval_seconds)
                await save_statistics()
        try:
            # Establish the reserve guard before accepting traffic instead of
            # returning 429 until the first periodic check five seconds later.
            await probe_resources()
            task = asyncio.create_task(sweep())
            if config.performance_log_interval_seconds:
                statistics_task = asyncio.create_task(statistics_loop())
            yield
        finally:
            if statistics_task is not None:
                statistics_task.cancel()
                await asyncio.gather(statistics_task, return_exceptions=True)
                await save_statistics()
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            await client.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.admission = admission
    app.state.admission_lock = lock
    if config.adaptive_admission:
        def reject_ingress():
            admission.counts['rejected_ingress'] += 1
            return error('request ingress capacity reached', 429, 'rate_limit_error',
                         retry_after=admission.retry_after(), code='ingress_capacity')
        app.add_middleware(IngressLimit, limit=config.max_num_seqs+config.admission_queue_size,
                           key=public_key, state=app.state, reject=reject_ingress,
                           timeout=config.request_timeout_seconds)
    app.add_middleware(RequestCounter, stats=performance)

    @app.get("/health")
    async def health():
        try:
            r = await client.get("/health", timeout=5)
            maintenance = maintenance_failed or mm_dirty or bool(caching and cleanup_scope())
            ready = r.status_code == 200 and not resources_blocked and not maintenance
            return JSONResponse({'ready': ready, 'reserve_guard_blocked': resources_blocked,
                                 'cache_maintenance_pending': maintenance}, status_code=200 if ready else 503)
        except httpx.HTTPError:
            return error("backend unavailable", 503, "server_error")

    def authorized(request):
        return request_authorized(request.headers.raw, public_key.encode(),
                                  anthropic_path=request.url.path in anthropic.ANTHROPIC_PATHS)

    def state_snapshot():
        value = admission.snapshot(clock())
        if not config.adaptive_admission:
            objective = 'idle' if static_requests == 0 else 'latency' if static_requests == 1 else 'throughput'
            value.update(active_sequences=active, active_requests=static_requests, workload_objective=objective,
                         reserved_tokens=None, reason='static_legacy', waiting_requests=0)
        return value

    @app.get('/v1/oryn/status')
    async def admission_status(request: Request):
        if not authorized(request):
            return error('invalid API key', 401, 'authentication_error')
        async with lock:
            return {**state_snapshot(), 'performance': performance.snapshot(time.monotonic()), 'retention_mode': config.retention, 'kv_retention_enabled': caching, 'preparing_requests': preparing,
                    'ingress_requests': getattr(getattr(app.state, 'ingress', None), 'active', 0),
                    'ingress_limit': getattr(getattr(app.state, 'ingress', None), 'limit', None),
                    'resource_signal': resource_signal,
                    'pending_cleanups': len(pending_cleanups), 'maintenance_failed': maintenance_failed,
                    'reserve_guard_blocked': resources_blocked, 'cache_maintenance_pending': bool(caching and cleanup_scope()),
                    'cache_counters': dict(cache_counts), 'trace_storage': 'bounded_memory_only',
                    'service_configuration': service_profile, 'supervisor': runtime_status}

    @app.get('/v1/oryn/configuration')
    async def service_configuration(request: Request):
        if not authorized(request):
            return error('invalid API key', 401, 'authentication_error')
        return {'configuration': service_profile, 'context_effective_tokens': config.max_model_len}

    @app.get('/metrics')
    async def admission_metrics(request: Request):
        if not authorized(request):
            return error('invalid API key', 401, 'authentication_error')
        async with lock:
            snapshot = state_snapshot()
            names = ('concurrency_limit', 'hard_concurrency_limit', 'active_sequences', 'waiting_requests',
                     'reserved_tokens', 'token_budget', 'hard_token_budget')
            lines = [f'oryn_{name} {snapshot[name]}' for name in names if snapshot[name] is not None]
            lines += [f'oryn_requests_{name}_total {value}' for name, value in snapshot['counts'].items()]
            lines += [f'oryn_cache_{name}_total {value}' for name, value in cache_counts.items()]
            measured = performance.snapshot(time.monotonic())
            for name in ('input_tokens', 'output_tokens', 'input_tokens_per_second', 'output_tokens_per_second',
                         'total_tokens_per_second', 'ttft_p50_seconds', 'ttft_mean_seconds', 'fastest_ttft_seconds'):
                if measured[name] is not None:
                    lines.append(f'oryn_performance_{name} {measured[name]}')
            native = measured['native_engine_throughput']
            if native['peak'] is not None:
                lines.append(f"oryn_engine_observed_peak_total_tokens_per_second {native['peak']['total_tokens_per_second']}")
                lines.append(f"oryn_engine_observed_peak_window_seconds {native['peak']['window_seconds']}")
        return Response('\n'.join(lines)+'\n', media_type='text/plain')

    @app.get("/v1/models")
    async def models(request: Request):
        if not authorized(request):
            return error("invalid API key", 401, "authentication_error")
        return {"object": "list", "data": [{"id": config.served_model_name, "object": "model", "owned_by": "budian",
                                            "max_model_len": config.max_model_len}]}

    async def release(cost=1, ticket=None, outcome='completed'):
        nonlocal active, static_requests, mm_dirty
        async with lock:
            active -= cost
            if ticket is None:
                static_requests -= 1
            if ticket is not None:
                admission.finish(ticket, clock(), outcome)
            if active == 0 and mm_used and not image_retention:
                mm_dirty = True
                try:
                    await clear_multimodal()
                except httpx.HTTPError:
                    pass  # Next admission retries; no further work proceeds on a failed clear.
            notify()

    async def acquire(request, cost, tokens, budget, deadline):
        nonlocal active
        async with lock:
            ticket = admission.enqueue(cost, tokens, budget.count, not budget.exact, clock())
        wake = asyncio.Event()
        queue_deadline = min(deadline, time.monotonic() + config.admission_queue_timeout_seconds)
        try:
            while True:
                async with lock:
                    if maintenance_failed:
                        raise httpx.HTTPError('admission cleanup failed; restart required')
                    scope = cleanup_scope() if caching else None
                    if (not resources_blocked and not (scope and active) and admission.can_start(ticket, clock())):
                        if mm_dirty:
                            await clear_multimodal()
                        if scope:
                            await reset(scope)
                        if admission.start(ticket, clock()):
                            active += cost
                            waiters.pop(ticket.number, None)
                            notify()
                            return ticket
                    wake.clear()
                    waiters[ticket.number] = wake
                    retry = admission.retry_after()
                remaining = queue_deadline - time.monotonic()
                if remaining <= 0:
                    raise AdmissionError('admission_queue_timeout', retry)
                if await request.is_disconnected():
                    raise ClientDisconnect()
                try:
                    await asyncio.wait_for(wake.wait(), min(.1, remaining))
                except TimeoutError:
                    pass
        except BaseException as exc:
            reason = ('queue_timeout' if isinstance(exc, AdmissionError) else
                      'queue_failed' if isinstance(exc, httpx.HTTPError) else 'cancelled_queue')
            async def remove_waiter():
                async with lock:
                    waiters.pop(ticket.number, None)
                    admission.cancel_wait(ticket, reason)
                    notify()
            await owned_cleanup(remove_waiter())
            raise

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def completion(request: Request):
        deadline = time.monotonic() + config.request_timeout_seconds
        try:
            async with asyncio.timeout(config.request_timeout_seconds):
                return await complete(request, deadline)
        except TimeoutError:
            return error('request deadline exceeded', 504, 'server_error', code='request_deadline_exceeded')

    async def complete(request, deadline, *, chat_body=None):
        nonlocal active, static_requests, mm_used, preparing
        received_at = deadline - config.request_timeout_seconds
        if not authorized(request):
            return error("invalid API key", 401, "authentication_error")
        if maintenance_failed:
            return error('admission cleanup failed; restart required', 503, 'server_error')
        backend_path = '/v1/chat/completions' if chat_body is not None else request.url.path
        body = chat_body
        if body is None:
            data = bytearray()
            try:
                async for chunk in request.stream():
                    data.extend(chunk)
                    if len(data) > config.max_body_bytes:
                        return error("request too large", 413)
            except ClientDisconnect:
                return error("client disconnected", 400)
            try:
                body = json.loads(data, parse_constant=invalid_constant, parse_float=finite_float)
                if not isinstance(body, dict):
                    raise ValueError()
                validate_unicode(body)
            except (ValueError, UnicodeError, RecursionError):
                return error("invalid JSON object", 400)
        try:
            body, normalized = normalize(body, backend_path, config.api_compatibility)
        except (ValueError, TypeError, KeyError, RecursionError):
            return error("invalid request or ambiguous tool-call format", 400)
        if body.get("model", config.served_model_name) != config.served_model_name:
            return error("unknown model", 404)
        if type(body.get("stream", False)) is not bool:
            return error("stream must be boolean", 400)
        cost = body.get("n", 1)
        if resources_blocked and not config.adaptive_admission:
            return error('GPU/RAM reserve guard unavailable or under pressure', 429, 'rate_limit_error')
        if type(cost) is not int or not 1 <= cost <= config.max_num_seqs:
            return error("n exceeds configured sequence capacity", 400)
        if "best_of" in body and (type(body["best_of"]) is not int or body["best_of"] != cost):
            return error("best_of must equal n in strict mode", 400)
        for name, low, high in (("temperature", 0, 2), ("top_p", 0, 1), ("presence_penalty", -2, 2), ("frequency_penalty", -2, 2)):
            if name in body:
                value = body[name]
                if type(value) not in {int, float} or not low <= value <= high or (name == "top_p" and value == 0):
                    return error(f"invalid {name}", 400)
        for name in ("max_tokens", "max_completion_tokens"):
            if name in body and (type(body[name]) is not int or not 1 <= body[name] <= config.max_output_tokens):
                return error(f"{name} exceeds configured range", 400)
        if "max_tokens" in body and "max_completion_tokens" in body:
            return error("supply only one output token limit", 400)
        if backend_path == "/v1/chat/completions":
            if "prompt" in body:
                return error("chat requests use messages, not prompt", 400)
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or any(not isinstance(m, dict) for m in messages):
                return error("messages must be a nonempty array of objects", 400)
            image_count = 0
            validated_images = {}
            videos = VideoBatch(config)
            for message in messages:
                if not isinstance(message.get("role"), str) or message["role"] not in {"system", "developer", "user", "assistant", "tool", "function"}:
                    return error("invalid message role", 400)
                content = message.get("content")
                if content is not None and not isinstance(content, (str, list)):
                    return error("invalid message content", 400)
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            return error("invalid content part", 400)
                        if not isinstance(part.get("type"), str) or part["type"] not in {"text", "image_url", "video_url"}:
                            return error("unsupported content part", 400)
                        if part.get("type") == "text" and not isinstance(part.get("text"), str):
                            return error("invalid text content", 400)
                        if part.get("type") == "image_url":
                            image = part.get("image_url", {})
                            url = image.get("url", "") if isinstance(image, dict) else ""
                            if not config.vision_enabled:
                                return error("vision is not validated for this checkpoint", 400)
                            image_count += 1
                            if image_count > config.vision_max_images:
                                return error('request exceeds configured image count', 413)
                            try:
                                if not isinstance(url, str):
                                    raise ImageInputError('images must be inline Base64 PNG/JPEG/WebP')
                                if url not in validated_images:
                                    validated_images[url] = validate_inline(url, config.vision_max_image_bytes)
                            except ImageInputError as exc:
                                return error(str(exc), exc.status_code)
                        if part.get("type") == "video_url":
                            if not config.vision_enabled:
                                return error("vision is not validated for this checkpoint", 400)
                            if selected(config) != "vllm":
                                return error('video input requires the vLLM backend', 400)
                            video = part.get("video_url")
                            if isinstance(video, str):
                                video = part["video_url"] = {"url": video}
                            if not isinstance(video, dict):
                                return error('video_url must be an inline Base64 object or string', 400)
                            try:
                                part_fps(part)
                                videos.add(video.get("url"))
                            except VideoInputError as exc:
                                return error(str(exc), exc.status_code)
        elif not isinstance(body.get("prompt"), str) or "messages" in body:
            return error("completion requires a single prompt and no messages", 400)
        if config.system_prompt_enabled and config.model_identity == 'oryn':
            server_prompt = render_system_prompt(config.system_prompt)
            if backend_path == '/v1/chat/completions':
                inject_system_prompt(body['messages'], server_prompt)
            else:
                body['prompt'] = server_prompt + '\n\n' + body['prompt']
        # No client control over cache namespace, routing or engine-only extensions.
        if set(body) - FIELDS:
            return error("unsupported request fields", 400)
        body.setdefault("model", config.served_model_name)
        body.setdefault("temperature", config.temperature)
        body.setdefault("top_p", config.top_p)
        explicit_output = bool({"max_tokens", "max_completion_tokens"} & body.keys())
        if not explicit_output:
            body["max_tokens"] = config.max_output_tokens
        budget, ticket = None, None
        if config.adaptive_admission:
            async with lock:
                if preparing >= config.max_num_seqs + config.admission_queue_size:
                    return error('preprocessing capacity reached', 429, 'rate_limit_error',
                                 retry_after=admission.retry_after(), code='preprocessing_capacity')
                preparing += 1
            try:
                budget = await prompt_budget(body, config, client)
            finally:
                # This scalar decrement is atomic within the event loop and
                # must not wait for cache-maintenance I/O under the main lock.
                preparing -= 1
            output = body.get('max_completion_tokens', body.get('max_tokens'))
            if budget.exact:
                if not explicit_output and budget.count < budget.context_limit:
                    output = body['max_tokens'] = min(output, budget.context_limit - budget.count)
                if budget.count + output > budget.context_limit:
                    return error('prompt plus output exceeds the supported context length', 400,
                                 code='context_length_exceeded')
            elif output > budget.context_limit:
                if explicit_output:
                    return error('output budget exceeds the supported context length', 400, code='context_length_exceeded')
                output = body['max_tokens'] = budget.context_limit
        session = None
        if caching:
            # Session IDs are namespaces within the authenticated deployment, not identities.
            # Without a session header, each request is isolated and cannot reuse another request's cache.
            session = request.headers.get("x-budian-session")
            if session is not None and len(session) > 256:
                return error("session header too long", 400)
            if session is None or not session.strip():
                session = secrets.token_hex(32)
        if not config.adaptive_admission and lock.locked():
            return error("cache maintenance in progress", 429, "rate_limit_error")
        if config.adaptive_admission:
            try:
                tokens = min(budget.context_limit, budget.count + output) * cost
                ticket = await acquire(request, cost, tokens, budget, deadline)
            except AdmissionError as exc:
                return error(exc.reason, 429, 'rate_limit_error', retry_after=exc.retry_after, code=exc.reason)
            except ClientDisconnect:
                return error('client disconnected while queued', 499, 'request_cancelled')
            except httpx.HTTPError:
                return error('cache maintenance unavailable', 503, 'server_error')
        else:
            async with lock:
                if active + cost > config.max_num_seqs:
                    return error("concurrency limit reached", 429, "rate_limit_error")
                if mm_dirty:
                    try:
                        await clear_multimodal()
                    except httpx.HTTPError:
                        return error("multimodal cache reset unavailable", 503, "server_error")
                scope = cleanup_scope()
                if caching and scope:
                    if active:
                        return error("cache expiry is draining active requests", 429, "rate_limit_error")
                    try:
                        await reset(scope)
                    except httpx.HTTPError:
                        return error("cache reset unavailable", 503, "server_error")
                active += cost
                static_requests += 1
        # No await between reservation and installing its finalizer.
        upstream = None
        log_write = None
        handed_off = False
        finalized = False
        outcome = 'failed'
        observed_ttft, observed_usage = None, None
        async def finalize():
            nonlocal finalized
            if finalized:
                return
            finalized = True
            try:
                if log_write is not None:
                    await asyncio.gather(log_write, return_exceptions=True)
                if upstream is not None:
                    await upstream.aclose()
            finally:
                try:
                    await release(cost, ticket, outcome)
                finally:
                    performance.record(outcome, time.monotonic() - received_at, observed_ttft, observed_usage)

        async def backend_io(awaitable):
            """Watch disconnect only after the request body has been consumed."""
            stopped = asyncio.Event()
            operation = asyncio.ensure_future(awaitable)
            async def disconnected():
                while not stopped.is_set():
                    if await request.is_disconnected():
                        return
                    if stopped.is_set():
                        return
                    await asyncio.sleep(.05)
            watcher = asyncio.create_task(disconnected())
            try:
                try:
                    done, _ = await asyncio.wait({operation, watcher}, return_when=asyncio.FIRST_COMPLETED)
                    if operation not in done:
                        raise ClientDisconnect()
                    result = await operation
                finally:
                    stopped.set()
                    watcher.cancel()
                    if not operation.done():
                        operation.cancel()
                    await asyncio.gather(watcher, operation, return_exceptions=True)
            except BaseException:
                # A completed send may own a response before the caller gets
                # its return value; cancellation during watcher cleanup must
                # close that untransferred response as well.
                if operation.done() and not operation.cancelled():
                    try:
                        candidate = operation.result()
                    except (Exception, asyncio.CancelledError):
                        candidate = None
                    if isinstance(candidate, httpx.Response):
                        await asyncio.shield(candidate.aclose())
                raise
            return result

        try:
            if caching:
                body["cache_salt"] = hmac.new(salt_secret, session.encode(), hashlib.sha256).hexdigest()
                if config.session_kv_mode != 'off':
                    # Injected after normalize, which rejects client ENGINE_FIELDS.
                    params = body.get("kv_transfer_params")
                    if not isinstance(params, dict):
                        params = {}
                    # The engine only needs a stable opaque namespace. Keep
                    # the client-provided header out of upstream request
                    # state and out of engine diagnostics.
                    params[SESSION_KEY] = body['cache_salt']
                    body["kv_transfer_params"] = params
            for message in body.get("messages", []):
                if isinstance(message.get("content"), list):
                    for part in message["content"]:
                        if part["type"] == "image_url":
                            media_url = part["image_url"]["url"]
                        elif part["type"] == "video_url":
                            video = part["video_url"]
                            media_url = video["url"] if isinstance(video, dict) else video
                        else:
                            continue
                        mm_used = True
                        part["uuid"] = update_ascii(hmac.new(body["cache_salt"].encode(), digestmod=hashlib.sha256), media_url).hexdigest() if caching and image_retention else secrets.token_hex(32)
            if config.retention in {'data_retention', 'logs_and_kv'}:
                log_write = asyncio.create_task(asyncio.to_thread(append_request_log, config.state_dir, body, request_log_lock))
                await asyncio.shield(log_write)
            started_io = time.monotonic()
            upstream = await backend_io(client.send(client.build_request("POST", backend_path, json=body), stream=True))
            if upstream.status_code >= 400:
                code = upstream.status_code if upstream.status_code in {400, 403, 404, 413, 429, 503, 504} else 502
                if code == 429:
                    async with lock:
                        admission.observe({'num_requests_waiting': config.max_num_seqs + 1}, clock())
                    return error('backend temporarily overloaded', 429, 'rate_limit_error',
                                 retry_after=admission.retry_after(), code='backend_overloaded')
                return error("backend rejected request", code, "server_error" if code >= 500 else "invalid_request_error")
            response_headers = {"Cache-Control": "no-store"}
            if normalized:
                response_headers["X-Budian-Compatibility"] = "normalized"
            if budget is not None:
                response_headers['X-Oryn-Token-Budget'] = 'exact' if budget.exact else 'estimated'
            if upstream.headers.get("x-budian-safety") in {"allow", "incomplete-allow"}:
                response_headers["X-Budian-Safety"] = upstream.headers["x-budian-safety"]
            if body.get("stream"):
                async def chunks():
                    nonlocal outcome, observed_ttft, observed_usage
                    timing = StreamTiming(cost)
                    gate = SSEGate()
                    try:
                        async with asyncio.timeout(max(0, deadline - time.monotonic())):
                            async for chunk in upstream.aiter_bytes():
                                relayed = gate.feed(chunk)
                                if relayed and timing.feed(relayed):
                                    observed_ttft = time.monotonic() - received_at
                                    async with lock:
                                        admission.first_token(time.monotonic() - started_io, clock())
                                if relayed:
                                    yield relayed
                                if gate.saw_done:
                                    break
                        observed_usage = timing.usage
                        if timing.error:
                            outcome = 'failed'
                        elif timing.terminal:
                            outcome = 'completed'
                        else:
                            outcome = 'failed'
                            # A forwarded partial oversized line must not absorb
                            # the subsequent error event into the same SSE line.
                            separator = b'\n\n' if gate.long_line else b''
                            yield separator + b'data: {"error":{"message":"upstream stream ended without a terminal result","type":"server_error","code":"502"}}\n\ndata: [DONE]\n\n'
                            return
                        yield b'data: [DONE]\n\n'
                    except (TimeoutError, httpx.TimeoutException):
                        outcome = 'failed'
                        yield (b'\n\n' if gate.long_line else b'') + b'data: {"error":{"message":"request deadline exceeded","type":"server_error","code":"504"}}\n\ndata: [DONE]\n\n'
                    except httpx.HTTPError:
                        outcome = 'failed'
                        yield (b'\n\n' if gate.long_line else b'') + b'data: {"error":{"message":"upstream stream interrupted","type":"server_error","code":"502"}}\n\ndata: [DONE]\n\n'
                    except Exception:
                        outcome = 'failed'
                        yield (b'\n\n' if gate.long_line else b'') + b'data: {"error":{"message":"upstream stream failed","type":"server_error","code":"502"}}\n\ndata: [DONE]\n\n'
                handed_off = True
                outcome = 'cancelled'
                return ManagedStreamingResponse(chunks(), cleanup=finalize, media_type="text/event-stream", headers=response_headers)
            content = await backend_io(upstream.aread())
            try:
                result = json.loads(content)
                if not isinstance(result, dict) or result.get('error'):
                    return error('invalid upstream response', 502, 'server_error')
            except (ValueError, RecursionError):
                return error('invalid upstream response', 502, 'server_error')
            outcome = 'completed'
            observed_usage = usage_counts(result.get('usage'))
            return Response(content, media_type="application/json", headers=response_headers)
        except ClientDisconnect:
            outcome = 'cancelled'
            return error('client disconnected', 499, 'request_cancelled')
        except asyncio.CancelledError:
            outcome = 'cancelled'
            raise
        except httpx.TimeoutException:
            return error("backend timed out", 504, "server_error")
        except (httpx.HTTPError, ValueError, OSError):
            return error("backend unavailable", 503, "server_error")
        finally:
            if not handed_off:
                await asyncio.shield(finalize())

    @app.post(anthropic.MESSAGES_PATH)
    @app.post(anthropic.COUNT_TOKENS_PATH)
    async def messages(request: Request):
        deadline = time.monotonic() + config.request_timeout_seconds
        count_only = request.url.path == anthropic.COUNT_TOKENS_PATH
        if not authorized(request):
            return anthropic_error('invalid API key', 401)
        try:
            async with asyncio.timeout(config.request_timeout_seconds):
                data = bytearray()
                async for chunk in request.stream():
                    if len(data) + len(chunk) > config.max_body_bytes:
                        return anthropic_error('request too large', 413)
                    data.extend(chunk)
                try:
                    raw = json.loads(data, parse_constant=invalid_constant, parse_float=finite_float)
                    validate_unicode(raw)
                    body = anthropic.to_chat(raw, count_only=count_only)
                except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                    return anthropic_error('invalid or unsupported Messages request', 400)
                if count_only:
                    return await count_message_tokens(body)
                stops = body.get('stop', [])
                result = await complete(request, deadline, chat_body=body)
                if result.status_code >= 400:
                    message = json.loads(result.body)['error']['message']
                    return anthropic_error(message, result.status_code, result.headers)
                headers = {k: v for k, v in result.headers.items() if k not in {'content-type', 'content-length'}}
                if isinstance(result, ManagedStreamingResponse):
                    return ManagedStreamingResponse(
                        anthropic.stream_from_chat(result.body_iterator, config.served_model_name, stops),
                        cleanup=result.cleanup, media_type='text/event-stream', headers=headers)
                try:
                    content = anthropic.from_chat(json.loads(result.body), config.served_model_name, stops)
                except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                    return anthropic_error('invalid upstream response', 502)
                return JSONResponse(content, headers=headers)
        except TimeoutError:
            return anthropic_error('request deadline exceeded', 504)
        except ClientDisconnect:
            return anthropic_error('client disconnected', 499)

    async def count_message_tokens(body):
        if body['model'] != config.served_model_name:
            return anthropic_error('unknown model', 404)
        if selected(config) != 'vllm':
            return anthropic_error('token counting is unavailable on this backend', 501)
        if body.get('tool_choice') not in (None, 'auto'):
            return anthropic_error('token counting requires automatic tool choice', 400)
        if estimated_prompt(body, config.max_model_len).source.startswith('visual'):
            return anthropic_error('token counting supports text only', 400)
        if config.system_prompt_enabled and config.model_identity == 'oryn':
            inject_system_prompt(body['messages'], render_system_prompt(config.system_prompt))
        result = await backend_token_count(body, client, config.admission_tokenize_timeout_seconds)
        if result is None:
            return anthropic_error('tokenizer unavailable', 503)
        return JSONResponse({'input_tokens': result[0]}, headers={'Cache-Control': 'no-store'})

    @app.post("/v1/responses")
    async def responses(request: Request):
        deadline = time.monotonic() + config.request_timeout_seconds
        try:
            async with asyncio.timeout(config.request_timeout_seconds):
                return await respond(request, deadline)
        except TimeoutError:
            return error('request deadline exceeded', 504, 'server_error', code='request_deadline_exceeded')

    async def respond(request, deadline):
        if not authorized(request):
            return error("invalid API key", 401, "authentication_error")
        data = bytearray()
        try:
            async for chunk in request.stream():
                data.extend(chunk)
                if len(data) > config.max_body_bytes:
                    return error("request too large", 413)
            raw = json.loads(data, parse_constant=invalid_constant, parse_float=finite_float)
            validate_unicode(raw)
            body = to_chat(raw, config.api_compatibility)
            if body.get("n", 1) != 1:
                raise ValueError("Responses supports one output sequence")
            serialized = json.dumps(body, ensure_ascii=False).encode()
        except (ValueError, TypeError, KeyError, RecursionError, ClientDisconnect):
            return error("invalid or unsupported stateless Responses input; full input is required and enrichment is unavailable", 400)
        consumed = False
        async def receive():
            nonlocal consumed
            if not consumed:
                consumed = True
                return {"type": "http.request", "body": serialized, "more_body": False}
            return await request.receive()
        scope = {**request.scope, "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions"}
        result = await complete(Request(scope, receive), deadline)
        if result.status_code >= 400:
            return result
        headers = {k: v for k, v in result.headers.items() if k.lower() not in {"content-type", "content-length"}}
        headers["X-Budian-Compatibility"] = "responses-bridge"
        if isinstance(result, ManagedStreamingResponse):
            return ManagedStreamingResponse(stream_from_chat(result.body_iterator, config.served_model_name, body,
                                            buffered=config.responses_fragment_buffering), cleanup=result.cleanup,
                                            media_type="text/event-stream", headers=headers)
        try:
            return JSONResponse(from_chat(json.loads(result.body), config.served_model_name, body), headers=headers)
        except (ValueError, TypeError, KeyError, IndexError, RecursionError):
            return error("invalid upstream response", 502, "server_error")

    return app

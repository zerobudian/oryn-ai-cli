"""Local MLX text backend. Imports Metal only inside its dedicated engine thread."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import gc
import hmac
import inspect
import json
import os
from pathlib import Path
import queue
import threading
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

from .config import load
from .gateway import ManagedStreamingResponse, error, invalid_constant, finite_float
from .model import json_object
from .vision import ImageInputError


class RequestError(ValueError):
    """A fixed diagnostic safe to return without echoing request contents."""


class CancelledGeneration(Exception):
    pass


class BackendUnavailable(RuntimeError):
    pass


class StopFilter:
    """Withhold a stop-prefix suffix so no partial stop leaks over SSE."""
    def __init__(self, stops):
        self.stops, self.pending = stops, ''

    def feed(self, text, final=False):
        self.pending += text
        positions = [self.pending.find(stop) for stop in self.stops]
        positions = [p for p in positions if p >= 0]
        if positions:
            output, self.pending = self.pending[:min(positions)], ''
            return output, True
        keep = max((n for stop in self.stops for n in range(1, min(len(stop), len(self.pending)) + 1)
                    if self.pending.endswith(stop[:n])), default=0) if not final else 0
        output = self.pending[:-keep] if keep else self.pending
        self.pending = self.pending[-keep:] if keep else ''
        return output, False


def validate_request(body, config):
    if not isinstance(body, dict):
        raise RequestError('request must be an object')
    supported = {'model', 'messages', 'prompt', 'stream', 'stream_options', 'max_tokens',
                 'max_completion_tokens', 'temperature', 'top_p', 'seed', 'stop', 'n', 'user',
                 'tools', 'tool_choice', 'parallel_tool_calls', 'response_format', 'logprobs',
                 'top_logprobs', 'frequency_penalty', 'presence_penalty', 'logit_bias', 'echo'}
    if set(body) - supported:
        raise RequestError('request contains fields unsupported by the MLX text backend')
    if body.get('tools') or body.get('tool_choice', 'none') not in ('none', None):
        raise RequestError('tool calling is unavailable on the first MLX backend')
    if body.get('response_format', {'type': 'text'}) != {'type': 'text'}:
        raise RequestError('structured output is unavailable on the first MLX backend')
    if any(body.get(k) not in (None, False, 0, {}) for k in
           ('logprobs', 'top_logprobs', 'frequency_penalty', 'presence_penalty', 'logit_bias', 'echo')):
        raise RequestError('logprobs, penalties, logit bias and echo are unavailable on the first MLX backend')
    if type(body.get('n', 1)) is not int or body.get('n', 1) != 1:
        raise RequestError('MLX supports n=1 only')
    if 'messages' in body:
        if 'prompt' in body or not isinstance(body['messages'], list) or not body['messages']:
            raise RequestError('provide messages or a prompt')
        for message in body['messages']:
            if (not isinstance(message, dict) or message.get('role') not in {'system', 'user', 'assistant'}
                    or message.get('tool_calls') or 'tool_call_id' in message):
                raise RequestError('MLX first release accepts text system/user/assistant messages only')
            content = message.get('content')
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        raise RequestError('invalid MLX content part')
                    if part.get('type') == 'text' and isinstance(part.get('text'), str):
                        continue
                    if part.get('type') == 'image_url' and config.vision_enabled:
                        image = part.get('image_url')
                        if (message['role'] != 'user' or not isinstance(image, dict) or
                                not isinstance(image.get('url'), str) or image.get('detail', 'auto') not in (None, 'auto')):
                            raise RequestError('MLX images require user messages, inline data and detail=auto')
                        continue
                    raise RequestError('image content requires the enabled MLX vision backend')
            elif not isinstance(content, str):
                raise RequestError('MLX messages require text content')
    elif not isinstance(body.get('prompt'), str):
        raise RequestError('provide messages or a text prompt')
    maximum = body.get('max_completion_tokens', body.get('max_tokens', config.max_output_tokens))
    if type(maximum) is not int or not 1 <= maximum <= config.max_model_len:
        raise RequestError('invalid output token budget')
    if 'max_tokens' in body and 'max_completion_tokens' in body and body['max_tokens'] != maximum:
        raise RequestError('conflicting output token budgets')
    for name, lower, upper in (('temperature', 0, 2), ('top_p', 0, 1)):
        value = body.get(name, getattr(config, name))
        if type(value) not in (int, float) or not lower <= value <= upper or name == 'top_p' and value == 0:
            raise RequestError('invalid sampling parameters')
    seed = body.get('seed')
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise RequestError('MLX seed must be an unsigned 32-bit integer')
    stops = body.get('stop')
    stops = [] if stops is None else stops
    stops = [stops] if isinstance(stops, str) else stops
    if not isinstance(stops, list) or len(stops) > 16 or any(not isinstance(s, str) or not 1 <= len(s) <= 1024 for s in stops):
        raise RequestError('stop must contain at most 16 nonempty strings of at most 1024 characters')
    if type(body.get('stream', False)) is not bool:
        raise RequestError('stream must be boolean')
    options = body.get('stream_options', {})
    if not isinstance(options, dict) or set(options) - {'include_usage'} or type(options.get('include_usage', False)) is not bool:
        raise RequestError('invalid stream options')
    return maximum, stops


@dataclass
class Job:
    stopped: threading.Event = field(default_factory=threading.Event)
    output: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=16))
    future: object = None
    deadline: float = float('inf')
    cancelled_at: float | None = None

    def cancel(self, now=None):
        if self.cancelled_at is None:
            self.cancelled_at = time.monotonic() if now is None else now
        self.stopped.set()

    def put(self, value):
        while not self.stopped.is_set():
            try:
                self.output.put(value, timeout=.1)
                return
            except queue.Full:
                continue

    async def next(self):
        while True:
            now = time.monotonic()
            if now >= self.deadline:
                self.cancel(now)
                return ('error', ('MLX request deadline exceeded', 504))
            if self.stopped.is_set() and not self.future.done():
                return ('error', ('MLX generation cancelled; native cleanup may still be pending', 503))
            try:
                return await asyncio.to_thread(self.output.get, True, .1)
            except queue.Empty:
                if self.future.done():
                    try:
                        return self.output.get_nowait()
                    except queue.Empty:
                        return ('error', ('MLX worker ended without a result', 503))


class Engine:
    def __init__(self, config, memory):
        self.config, self.memory = config, memory
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='oryn-mlx')
        self.guard = threading.Lock()
        self.job = None
        self.healthy = True
        self.core = self.model = self.tokenizer = None

    async def load(self):
        await asyncio.wrap_future(self.executor.submit(self._load))

    def _load(self):
        import mlx.core as mx
        from mlx_lm import load as load_model
        self.core = mx
        root = Path(self.config.repository.path).resolve(strict=True)
        self._configure_memory(root)
        self.model, self.tokenizer = load_model(str(root), tokenizer_config={'trust_remote_code': False, 'local_files_only': True},
                                              lazy=False, trust_remote_code=False)

    def _configure_memory(self, root):
        if self.core.metal.is_available():
            import psutil
            from .apple import memory_plan
            device = self.core.device_info()
            device['memory_available'] = int(psutil.virtual_memory().available)
            current = memory_plan(self.config, device)
            self.memory['memory_limit_bytes'] = min(self.memory['memory_limit_bytes'], current['memory_limit_bytes'])
            weights = sum(path.stat().st_size for path in root.glob('*.safetensors'))
            if weights + self.memory['allocator_cache_limit_bytes'] >= self.memory['memory_limit_bytes']:
                raise ValueError('weights no longer fit the current MLX memory budget after startup allocations')
        self.core.set_memory_limit(self.memory['memory_limit_bytes'])
        self.core.set_cache_limit(self.memory['allocator_cache_limit_bytes'])

    def submit(self, body):
        maximum, stops = validate_request(body, self.config)
        if not self.available():
            raise BackendUnavailable('MLX cleanup failed; restart the backend')
        if not self.guard.acquire(blocking=False):
            return None
        job = Job(deadline=time.monotonic() + self.config.request_timeout_seconds)
        self.job = job
        try:
            job.future = self.executor.submit(self._generate, job, body, maximum, stops)
        except BaseException:
            self.guard.release()
            raise
        return job

    def multimodal_cache_clearable(self):
        # No persistent image/feature/prompt caches are installed. Per-request
        # cleanup finishes before its terminal packet; do not acknowledge early.
        return self.available() and not self.guard.locked()

    def available(self, now=None):
        job = self.job
        if job is not None and job.future is not None and not job.future.done():
            now = time.monotonic() if now is None else now
            if now >= job.deadline:
                job.cancel(now)
            if job.cancelled_at is not None and now - job.cancelled_at >= self.config.shutdown_timeout_seconds:
                self.healthy = False
        return self.healthy

    def _responses(self, body, maximum, job):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        self._check_memory()
        if 'messages' in body:
            messages = []
            for message in body['messages']:
                message = dict(message)
                if isinstance(message['content'], list):
                    message['content'] = ''.join(p['text'] for p in message['content'])
                messages.append(message)
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        else:
            prompt = self.tokenizer.encode(body['prompt'])
        if not len(prompt) or len(prompt) + maximum > self.config.max_model_len:
            raise RequestError('prompt plus output budget exceeds the configured context length')
        if body.get('seed') is not None:
            self.core.random.seed(body['seed'])
        def progress(*args):
            if job.stopped.is_set() or time.monotonic() >= job.deadline:
                job.cancel()
                raise CancelledGeneration()
        return stream_generate(self.model, self.tokenizer, prompt, max_tokens=maximum,
                               sampler=make_sampler(temp=body.get('temperature', self.config.temperature),
                                                    top_p=body.get('top_p', self.config.top_p)),
                               prefill_step_size=self.config.mlx_prefill_step_size,
                               prompt_progress_callback=progress)

    def _check_memory(self):
        import psutil
        from .modes import host_reserve
        if (psutil.virtual_memory().available < host_reserve(self.config) * 2**30 or
                self.core.get_active_memory() >= self.memory['memory_limit_bytes']):
            raise MemoryError('inference memory reserve exhausted')

    def _generate(self, job, body, maximum, stops):
        iterator = None
        terminal = ('error', ('MLX produced no result', 503))
        try:
            iterator = self._responses(body, maximum, job)
            filtering = StopFilter(stops)
            for index, item in enumerate(iterator):
                if job.stopped.is_set() or time.monotonic() >= job.deadline:
                    job.cancel()
                    break
                if index % 16 == 0:
                    self._check_memory()
                text, stopped = filtering.feed(item.text, item.finish_reason is not None)
                if text:
                    job.put(('text', text))
                if stopped or item.finish_reason is not None:
                    terminal = ('done', {'finish_reason': 'stop' if stopped else item.finish_reason,
                                        'prompt_tokens': item.prompt_tokens,
                                        'completion_tokens': item.generation_tokens})
                    break
        except CancelledGeneration:
            pass
        except RequestError as exc:
            terminal = ('error', (str(exc), 400))
        except ImageInputError as exc:
            terminal = ('error', (str(exc), exc.status_code))
        except MemoryError:
            terminal = ('error', ('MLX memory allocation failed', 503))
        except Exception:
            terminal = ('error', ('MLX model/tokenizer generation failed', 503))
        finally:
            try:
                if iterator is not None:
                    iterator.close()
                iterator = None
                gc.collect()
                self.core.synchronize()
                self.core.clear_cache()
            except Exception:
                self.healthy = False
                terminal = ('error', ('MLX cleanup failed; restart the backend', 503))
            try:
                job.put(terminal)
            finally:
                if self.job is job:
                    self.job = None
                self.guard.release()

    async def close(self):
        if self.job is not None:
            self.job.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(self.job.future)), self.config.shutdown_timeout_seconds)
            except asyncio.TimeoutError:
                pass  # Supervisor enforces the process shutdown deadline.
        self.executor.shutdown(wait=False, cancel_futures=True)


def create_app(config, backend_key, engine):
    if not isinstance(backend_key, str) or not backend_key:
        raise ValueError('a nonempty backend authentication key is required')
    @asynccontextmanager
    async def lifespan(app):
        try:
            await engine.load()
            yield
        finally:
            await engine.close()
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    if config.safety_backend != 'disabled':
        from .local_safety import LocalSafetyMiddleware
        app.add_middleware(LocalSafetyMiddleware)

    def authorized(request):
        return hmac.compare_digest(request.headers.get('authorization', '').encode(), ('Bearer '+backend_key).encode())

    @app.get('/health')
    async def health(request: Request):
        if not authorized(request):
            return error('invalid backend key', 401)
        ready = engine.available()
        return JSONResponse({'backend': 'mlx', 'ready': ready}, status_code=200 if ready else 503)

    @app.post('/reset_mm_cache')
    @app.post('/reset_encoder_cache')
    async def reset_images(request: Request):
        if not authorized(request):
            return error('invalid backend key', 401)
        if not engine.multimodal_cache_clearable():
            return error('MLX image cleanup is still pending', 409)
        return {'success': True, 'persistent_cache': False}

    @app.post('/v1/chat/completions')
    @app.post('/v1/completions')
    async def completion(request: Request):
        if not authorized(request):
            return error('invalid backend key', 401)
        job = None
        handed_off = False
        watcher = None
        watcher_stop = asyncio.Event()
        try:
            data = bytearray()
            async for chunk in request.stream():
                data.extend(chunk)
                if len(data) > config.max_body_bytes:
                    return error('request too large', 413)
            body = json.loads(data, parse_constant=invalid_constant, parse_float=finite_float)
            job = engine.submit(body)
            if job is None:
                return error('MLX engine is busy or finishing cancellation', 429, 'rate_limit_error')
            async def watch_disconnect():
                while not watcher_stop.is_set() and not job.stopped.is_set() and not job.future.done():
                    if await request.is_disconnected():
                        job.cancel()
                        return
                    if watcher_stop.is_set():
                        return
                    await asyncio.sleep(.05)
            watcher = asyncio.create_task(watch_disconnect())
            first = await job.next()
            if first[0] == 'error':
                return error(*first[1], 'server_error' if first[1][1] >= 500 else 'invalid_request_error')
            identifier, created = 'cmpl-'+uuid.uuid4().hex, int(time.time())
            chat = request.url.path == '/v1/chat/completions'
            def packet(choice, usage=None):
                result = {'id': identifier, 'object': 'chat.completion.chunk' if chat else 'text_completion',
                          'created': created, 'model': config.served_model_name, 'choices': choice}
                if usage is not None:
                    result['usage'] = usage
                return result
            def usage(result):
                return {k: result[k] for k in ('prompt_tokens', 'completion_tokens')} | {
                    'total_tokens': result['prompt_tokens'] + result['completion_tokens']}
            async def cancel():
                job.cancel()
            if body.get('stream'):
                async def events():
                    try:
                        item = first
                        if chat:
                            yield 'data: '+json.dumps(packet([{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]))+'\n\n'
                        while True:
                            kind, value = item
                            if kind == 'error':
                                yield 'data: '+json.dumps({'error': {'message': value[0], 'type': 'server_error', 'code': str(value[1])}})+'\n\n'
                                break
                            if kind == 'done':
                                choice = {'index': 0, 'finish_reason': value['finish_reason'], **({'delta': {}} if chat else {'text': ''})}
                                yield 'data: '+json.dumps(packet([choice]))+'\n\n'
                                if body.get('stream_options', {}).get('include_usage'):
                                    yield 'data: '+json.dumps(packet([], usage(value)))+'\n\n'
                                yield 'data: [DONE]\n\n'
                                break
                            choice = {'index': 0, 'finish_reason': None, **({'delta': {'content': value}} if chat else {'text': value})}
                            yield 'data: '+json.dumps(packet([choice]), ensure_ascii=False)+'\n\n'
                            item = await job.next()
                    finally:
                        await cancel()
                response = ManagedStreamingResponse(events(), cleanup=cancel, media_type='text/event-stream', headers={'Cache-Control': 'no-store'})
                watcher_stop.set()
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
                handed_off = True
                return response
            text, item = [], first
            while item[0] == 'text':
                text.append(item[1])
                item = await job.next()
            if item[0] == 'error':
                return error(*item[1], 'server_error' if item[1][1] >= 500 else 'invalid_request_error')
            choice = {'index': 0, 'finish_reason': item[1]['finish_reason'],
                      **({'message': {'role': 'assistant', 'content': ''.join(text)}} if chat else {'text': ''.join(text)})}
            result = packet([choice], usage(item[1]))
            result['object'] = 'chat.completion' if chat else 'text_completion'
            return JSONResponse(result, headers={'Cache-Control': 'no-store'})
        except RequestError as exc:
            return error(str(exc), 400)
        except BackendUnavailable as exc:
            return error(str(exc), 503, 'server_error')
        except (ValueError, TypeError, UnicodeError, RecursionError, ClientDisconnect):
            return error('invalid or unsupported MLX text request', 400)
        finally:
            if job is not None and not handed_off:
                job.cancel()
            if watcher is not None:
                watcher_stop.set()
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            # A streamed response owns cancellation after this handler returns.
    return app


def probe(model_path='', vision=False):
    if vision:
        from .mlx_vision import probe as vision_probe
        return vision_probe(model_path)
    import mlx.core as mx
    from mlx_lm import load as load_model, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import _get_classes
    available = bool(mx.metal.is_available())
    device = mx.device_info() if available else {}
    if available:
        import psutil
        device['memory_available'] = int(psutil.virtual_memory().available)
    model_supported = False
    if model_path:
        source = json_object((Path(model_path).resolve(strict=True) / 'config.json').read_text())
        _get_classes(source)
        model_supported = True
    api = ('trust_remote_code' in inspect.signature(load_model).parameters and
           'max_tokens' in inspect.signature(stream_generate).parameters and
           'temp' in inspect.signature(make_sampler).parameters and
           all(callable(getattr(mx, name, None)) for name in ('set_memory_limit', 'set_cache_limit', 'clear_cache', 'synchronize', 'get_active_memory')))
    return {'available': available, 'device': device, 'api_supported': api, 'model_supported': model_supported}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--model', default='')
    parser.add_argument('--vision', action='store_true')
    parser.add_argument('--config')
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe(args.model, args.vision)))
        return
    if not args.config:
        parser.error('--config is required')
    config = load(args.config)
    from .apple import preflight
    from .model import inspect_model
    # The CLI already fingerprints the weights. Recheck headers/resources here,
    # rather than streaming a second full copy of a large export off disk.
    report = preflight(config, report=inspect_model(config.repository.path))
    if not report['ready']:
        raise ValueError('; '.join(report['problems']))
    key = os.environ['VLLM_API_KEY']
    import uvicorn
    engine_class = Engine
    if config.vision_enabled:
        from .mlx_vision import VisionEngine
        engine_class = VisionEngine
    uvicorn.run(create_app(config, key, engine_class(config, report['memory_plan'])), host='127.0.0.1',
                port=config.backend_port, access_log=False, log_level='critical',
                timeout_graceful_shutdown=config.shutdown_timeout_seconds)


if __name__ == '__main__':
    main()

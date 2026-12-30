"""CPU-only ASGI smoke benchmark. No network or model inference."""
import argparse
import asyncio
import os
from statistics import median
import tempfile
from time import perf_counter
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.gateway import create_app


async def burst(queue_timeout, size=128):
    async def backend(request):
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'count': 5, 'max_model_len': 128})
        if request.url.path.startswith('/reset_'):
            return httpx.Response(200, json={'success': True})
        await asyncio.sleep(.005)
        return httpx.Response(200, content=(
            b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
            b'data: {"choices":[{"index":0,"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'))

    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, BUDIAN_API_KEY='test-key'):
        config = Config(max_num_seqs=4, max_model_len=128, max_output_tokens=16,
                        system_prompt_enabled=False, admission_queue_size=128, state_dir=root,
                        admission_queue_timeout_seconds=queue_timeout)
        app = create_app(config, 'private', httpx.MockTransport(backend))

        async def request():
            first = None

            async def timed(scope, receive, send):
                async def capture(event):
                    nonlocal first
                    if first is None and b'"content":"ok"' in event.get('body', b''):
                        first = perf_counter()
                    await send(event)
                await app(scope, receive, capture)

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=timed),
                                         base_url='http://test') as client:
                start = perf_counter()
                response = await client.post('/v1/chat/completions',
                    headers={'Authorization': 'Bearer test-key'},
                    json={'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True})
                if (response.status_code == 200 and first and b'[DONE]' in response.content
                        and b'"error"' not in response.content):
                    return (first - start) * 1000
                return None

        begin = perf_counter()
        results = await asyncio.gather(*(request() for _ in range(size)))
        elapsed = perf_counter() - begin
        valid = [x for x in results if x is not None]
        return size - len(valid), median(valid) if valid else None, len(valid) / elapsed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-timeout', type=float, default=30)
    args = parser.parse_args()
    print('failures/128, median TTFT ms, successful requests/s')
    for _ in range(5):
        print(*asyncio.run(burst(args.queue_timeout)))

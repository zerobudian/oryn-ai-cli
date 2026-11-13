"""Loopback monitoring UI; no request bodies, tokens, content hashes or credentials are stored."""
import asyncio
from contextlib import asynccontextmanager
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import time

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

ASSETS = Path(__file__).with_name('dashboard_assets')


def resources():
    """Host/device wide sampled counters; unavailable values are explicitly absent."""
    host = {'memory_total_bytes': None, 'memory_available_bytes': None}
    try:
        fields = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            name, value = line.split(':', 1)
            if name in {'MemTotal', 'MemAvailable'}:
                fields[name] = int(value.split()[0]) * 1024
        host.update(memory_total_bytes=fields.get('MemTotal'), memory_available_bytes=fields.get('MemAvailable'))
    except (OSError, ValueError, IndexError):
        pass
    gpus = []
    try:
        probe = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2, check=True)
        if len(probe.stdout) > 65536:
            raise ValueError('oversized GPU telemetry')
        for row in list(csv.reader(io.StringIO(probe.stdout), skipinitialspace=True))[:64]:
            if len(row) != 6:
                raise ValueError('invalid GPU telemetry')
            values = []
            for raw in row[2:]:
                try:
                    value = float(raw)
                    values.append(value if math.isfinite(value) and value >= 0 else None)
                except ValueError:
                    values.append(None)
            gpus.append(dict(index=int(row[0]), name=row[1][:256], memory_used_mib=values[0],
                             memory_total_mib=values[1], utilization_percent=values[2], power_watts=values[3]))
    except (OSError, subprocess.SubprocessError, ValueError):
        return {'host': host, 'gpus': [], 'gpu_signal': 'unavailable'}
    return {'host': host, 'gpus': gpus, 'gpu_signal': 'sampled_device_wide'}


def create_app(config, transport=None, resource_reader=resources):
    key = os.environ.get(config.api_key_env, '')
    # Loopback transport must not follow an operator's HTTP proxy or redirects.
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{config.port}', transport=transport,
                                     trust_env=False, follow_redirects=False, timeout=3) as client:
            app.state.client = client
            yield
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    lock = asyncio.Lock()
    cached, sampled_at = None, float('-inf')

    @app.middleware('http')
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers.update({'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
                                 'Referrer-Policy': 'no-referrer',
                                 'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"})
        return response

    @app.get('/')
    async def index():
        return FileResponse(ASSETS / 'index.html')

    @app.get('/assets/{name}')
    async def asset(name: str):
        if name not in {'app.js', 'style.css'}:
            return JSONResponse({'error': 'not_found'}, status_code=404)
        return FileResponse(ASSETS / name)

    @app.get('/api/status')
    async def snapshot():
        nonlocal cached, sampled_at
        async with lock:
            now = time.monotonic()
            if cached is not None and now - sampled_at < 2:
                return cached
            try:
                async with app.state.client.stream('GET', '/v1/oryn/status', headers={'Authorization': f'Bearer {key}'}) as response:
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        data.extend(chunk)
                        if len(data) > 262144:
                            raise ValueError('oversized status')
                    import json
                    state = json.loads(data) if response.status_code == 200 else None
                    if state is not None and not isinstance(state, dict):
                        raise ValueError('invalid status')
                async with app.state.client.stream('GET', '/health', headers={'Authorization': f'Bearer {key}'}) as health:
                    ready = health.status_code == 200
            except (httpx.HTTPError, ValueError):
                state = None
                ready = False
            hardware = await asyncio.to_thread(resource_reader)
            cached = {'service': 'available' if state is not None and ready else 'unavailable', 'admission': state,
                      'resources': hardware, 'sampled_at_unix': time.time(),
                      'scope': 'host/device-wide samples; no inference performance claims'}
            sampled_at = time.monotonic()
            return cached
    return app


def main(path):
    import uvicorn
    from .config import load
    config = load(path)
    if config.dashboard_port is None:
        raise ValueError('dashboard is disabled')
    uvicorn.run(create_app(config), host=config.dashboard_host, port=config.dashboard_port,
                access_log=False, log_level='critical', timeout_graceful_shutdown=3)


if __name__ == '__main__':
    import sys
    main(sys.argv[1])

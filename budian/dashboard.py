"""Loopback monitoring UI; no request bodies, tokens, content hashes or credentials are stored."""
import asyncio
from contextlib import asynccontextmanager
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from .config import CONTEXT_LIMIT, NATIVE_CONTEXT_CEILING, finite_number
from .performance import append_snapshot
from .credentials import api_key

ASSETS = Path(__file__).with_name('dashboard_assets')

PHASES = {'starting', 'loading', 'binding', 'ready', 'recovering', 'stopping', 'stopped', 'exited',
          'failed', 'backend_failed', 'gateway_failed', 'load_timeout', 'dashboard_failed',
          'applying_context_ceiling', 'context_limit_failed'}
REASONS = {'backend_exited', 'backend_unhealthy', 'gateway_exited', 'engine_context_unavailable',
           'engine_context_ceiling_mismatch', 'verified_context_mismatch', 'engine_model_or_kv_capacity'}


def supervisor_state(config):
    """Only allow known operational fields from owner-written lifecycle files."""
    from .runtime import process_ticks
    def read(name, maximum):
        path = Path(config.state_dir) / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
            return {}
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    try:
        raw = read('health.json', 128 * 1024)
        record = read('service.json', 4096)
        ticks = record.get('start_ticks')
        running = isinstance(ticks, str) and ticks.isdigit() and process_ticks(record.get('pid')) == ticks
        phase = raw.get('phase')
        phase = phase if isinstance(phase, str) and phase in PHASES else 'unknown'
        if not running and phase in {'ready', 'starting', 'loading', 'binding', 'recovering', 'applying_context_ceiling'}:
            phase = 'exited'
        result = {'phase': phase, 'running': running}
        ready = read('ready-status.json', 4096).get('time_unix')
        if finite_number(ready) and 0 <= ready <= 253402300799:
            result['last_ready_time_unix'] = ready
        reason = raw.get('reason')
        if isinstance(reason, str) and reason in REASONS:
            result['reason'] = reason
        for field in ('restart_attempt', 'restart_limit', 'retry_delay_seconds'):
            value = raw.get(field)
            if type(value) is int and 0 <= value <= 60:
                result[field] = value
        error = raw.get('error_type')
        if error in ('ValueError', 'OSError', 'TimeoutError', 'RuntimeError', 'ImportError'):
            result['error_type'] = error
        context = raw.get('context')
        if isinstance(context, dict):
            result['context'] = {field: value for field in ('target_tokens', 'effective_tokens')
                                 if type(value := context.get(field)) is int and 0 < value <= NATIVE_CONTEXT_CEILING}
            reason = context.get('reason')
            if isinstance(reason, str) and reason in REASONS:
                result['context']['reason'] = reason
            for field in ('backend_error', 'backend_error_log'):
                value = context.get(field)
                if isinstance(value, str) and 0 < len(value) <= 512:
                    result['context'][field] = value
        return result
    except (OSError, ValueError, TypeError, OverflowError):
        return {'phase': 'unknown', 'running': False}


def public_configuration(value):
    """Display a small scalar summary, excluding prompts and local paths."""
    if not isinstance(value, dict):
        return None
    result = {}
    for key in ('backend', 'model_type', 'quantization', 'template_source', 'kv_dtype'):
        item = value.get(key)
        if isinstance(item, str) and len(item) <= 128 and all(c.isalnum() or c in '_.-' for c in item):
            result[key] = item
    for key in ('system_prompt_enabled', 'vision_enabled'):
        if type(value.get(key)) is bool:
            result[key] = value[key]
    sampling = value.get('sampling')
    if isinstance(sampling, dict):
        result['sampling'] = {k: v for k in ('temperature', 'top_p', 'default_output_tokens')
                              if finite_number(v := sampling.get(k)) and 0 <= v <= CONTEXT_LIMIT}
    return result


def deployment_status(directory):
    from .deployment import PHASES
    path = Path(directory) / 'deployment-status.json'
    try:
        if path.is_symlink() or path.stat().st_size > 4096:
            return None
        raw = json.loads(path.read_text())
        phase, timestamp = raw['phase'], raw['time_unix']
        if not isinstance(phase, str) or phase not in PHASES or not finite_number(timestamp):
            return None
        result = {'phase': phase, 'time_unix': timestamp}
        reason = raw.get('reason')
        if reason in ('candidate_failed', 'previous_release_unavailable', 'current_stop_failed',
                      'current_unhealthy', 'operator_rollback', 'activation_owner_exited', 'release_verification_failed'):
            result['reason'] = reason
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return None


def last_interruption(directory):
    """Read only the content-free, explicitly recognized supervisor record."""
    try:
        path = Path(directory) / 'last-interruption.json'
        if path.stat().st_size > 4096:
            return None
        value = json.loads(path.read_text())
        timestamp, exit_code, attempt = value['time_unix'], value['exit_code'], value['restart_attempt']
        kind = value['kind']
        valid_exit = (kind == 'backend_exited' and type(exit_code) is int and -255 <= exit_code <= 255 or
                      kind in {'gateway_exited', 'backend_unhealthy'} and exit_code is None)
        if (not valid_exit or type(timestamp) not in (int, float) or
                not 0 <= timestamp <= 253402300799 or type(attempt) is not int or not 1 <= attempt <= 2**31):
            return None
        return {'kind': kind, 'exit_code': exit_code, 'time_unix': timestamp,
                'restart_attempt': attempt}
    except (OSError, ValueError, TypeError, KeyError):
        return None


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
    try:
        fields = Path('/proc/stat').read_text().splitlines()[0].split()
        if fields[0] == 'cpu' and len(fields) >= 5:
            counters = [int(value) for value in fields[1:9]]
            host['cpu_jiffies'] = [sum(counters), counters[3] + (counters[4] if len(counters) > 4 else 0)]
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
            if values[2] is not None and values[2] > 100:
                values[2] = None
            if values[0] is not None and values[1] is not None and values[0] > values[1]:
                values[0] = None
            gpus.append(dict(index=int(row[0]), name=row[1][:256], memory_used_mib=values[0],
                             memory_total_mib=values[1], utilization_percent=values[2], power_watts=values[3]))
    except (OSError, subprocess.SubprocessError, ValueError):
        return {'host': host, 'gpus': [], 'gpu_signal': 'unavailable'}
    return {'host': host, 'gpus': gpus, 'gpu_signal': 'sampled_device_wide'}


class ResourceSummary:
    """Bounded arithmetic sample aggregates, not per-process GPU timings."""
    def __init__(self):
        self.metrics = {}
        self.samples = 0
        self.previous_cpu = None

    def add(self, hardware):
        self.samples += 1
        host = hardware.get('host', {})
        total, available = host.get('memory_total_bytes'), host.get('memory_available_bytes')
        values = {}
        cpu = host.get('cpu_jiffies')
        if (isinstance(cpu, list) and len(cpu) == 2 and
                all(type(v) is int and 0 <= v < 2**64 for v in cpu) and cpu[1] <= cpu[0]):
            if self.previous_cpu is not None:
                delta = cpu[0] - self.previous_cpu[0]
                idle = cpu[1] - self.previous_cpu[1]
                if delta > 0 and 0 <= idle <= delta:
                    values['host_cpu_utilization_percent'] = 100 * (delta - idle) / delta
            self.previous_cpu = cpu[:]
        else:
            self.previous_cpu = None
        if all(finite_number(v) and v >= 0 for v in (total, available)) and available <= total:
            values['host_memory_used_bytes'] = total - available
        for gpu in hardware.get('gpus', []):
            if not isinstance(gpu, dict):
                continue
            index = gpu.get('index')
            if type(index) is not int or not 0 <= index < 64:
                continue
            for field in ('memory_used_mib', 'utilization_percent', 'power_watts'):
                value = gpu.get(field)
                if field == 'utilization_percent' and finite_number(value) and value > 100:
                    continue
                if field == 'memory_used_mib' and finite_number(value):
                    capacity = gpu.get('memory_total_mib')
                    if finite_number(capacity) and capacity >= 0 and value > capacity:
                        continue
                values[f'gpu_{index}_{field}'] = value
        for name, value in values.items():
            if not finite_number(value) or value < 0:
                continue
            entry = self.metrics.setdefault(name, [0, 0.0, 0.0])
            entry[0] += 1
            # The running sum can overflow even when every sample is finite.
            # Maintain the mean directly; both operands are nonnegative.
            entry[1] += (value - entry[1]) / entry[0]
            entry[2] = max(entry[2], value)

    def snapshot(self):
        return {'samples': self.samples, 'metrics': {
            name: {'samples': n, 'mean': mean, 'peak': peak}
            for name, (n, mean, peak) in self.metrics.items()},
            'scope': 'dashboard lifetime; arithmetic means and peaks of host/device-wide samples, not GPU execution time'}


def create_app(config, transport=None, resource_reader=resources):
    initial_key = api_key(config)
    summary = ResourceSummary()
    hardware = {'host': {}, 'gpus': [], 'gpu_signal': 'unavailable'}
    hardware_sampled_at = None
    log_failures = 0
    async def sample():
        nonlocal hardware, hardware_sampled_at
        try:
            value = await asyncio.to_thread(resource_reader)
            if not isinstance(value, dict) or not isinstance(value.get('host'), dict) or not isinstance(value.get('gpus'), list):
                raise ValueError('invalid resource sample')
            summary.add(value)
            hardware = value
            hardware_sampled_at = time.time()
        except (OSError, ValueError, TypeError):
            hardware = {'host': {}, 'gpus': [], 'gpu_signal': 'unavailable'}
            hardware_sampled_at = None

    async def collect():
        nonlocal log_failures
        last_log = time.monotonic()
        while True:
            await asyncio.sleep(2)
            await sample()
            now = time.monotonic()
            if config.performance_log_interval_seconds and now - last_log >= config.performance_log_interval_seconds:
                write = asyncio.create_task(asyncio.to_thread(append_snapshot, config.state_dir, summary.snapshot(),
                                                               name='resource-performance.jsonl'))
                try:
                    await asyncio.shield(write)
                except asyncio.CancelledError:
                    await asyncio.gather(write, return_exceptions=True)
                    raise
                except (OSError, ValueError):
                    log_failures += 1
                last_log = now

    # Loopback transport must not follow an operator's HTTP proxy or redirects.
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{config.port}', transport=transport,
                                     trust_env=False, follow_redirects=False, timeout=3) as client:
            app.state.client = client
            await sample()
            task = asyncio.create_task(collect())
            cancel_recovery = threading.Event()
            async def recover():
                from .deployment import recover_interrupted
                while True:
                    await asyncio.sleep(2)
                    operation = asyncio.create_task(asyncio.to_thread(
                        recover_interrupted, os.environ['ORYN_DEPLOYMENT_ROOT'], True,
                        cancelled=cancel_recovery))
                    try:
                        await asyncio.shield(operation)
                    except asyncio.CancelledError:
                        cancel_recovery.set()
                        await asyncio.gather(operation, return_exceptions=True)
                        raise
                    except (OSError, ValueError, KeyError, TypeError):
                        pass  # The durable status preserves the recovery failure.
            recovery = asyncio.create_task(recover()) if os.environ.get('ORYN_DEPLOYMENT_ROOT') else None
            try:
                yield
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if recovery is not None:
                    cancel_recovery.set()
                    recovery.cancel()
                    await asyncio.gather(recovery, return_exceptions=True)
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
                key = await asyncio.to_thread(api_key, config) or initial_key or ''
                async with app.state.client.stream('GET', '/v1/oryn/status', headers={'Authorization': f'Bearer {key}'}) as response:
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        data.extend(chunk)
                        if len(data) > 262144:
                            raise ValueError('oversized status')
                    state = json.loads(data) if response.status_code == 200 else None
                    if state is not None and not isinstance(state, dict):
                        raise ValueError('invalid status')
                async with app.state.client.stream('GET', '/health', headers={'Authorization': f'Bearer {key}'}) as health:
                    ready = health.status_code == 200
            except (httpx.HTTPError, ValueError):
                state = None
                ready = False
            if state is not None:
                state['service_configuration'] = public_configuration(state.get('service_configuration'))
            cached = {'service': 'available' if state is not None and ready else 'unavailable', 'admission': state,
                      'supervisor': await asyncio.to_thread(supervisor_state, config),
                      'deployment': await asyncio.to_thread(deployment_status, config.state_dir),
                      'resources': hardware, 'resources_sampled_at_unix': hardware_sampled_at,
                      'resource_summary': summary.snapshot(),
                      'last_interruption': await asyncio.to_thread(last_interruption, config.state_dir),
                      'resource_log_failures': log_failures, 'sampled_at_unix': time.time(),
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

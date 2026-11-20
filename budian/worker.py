import asyncio
import json
import os
from pathlib import Path
import resource
import secrets
import signal
import subprocess
import sys
import time

import httpx
import uvicorn

from .config import load
from .gateway import create_app
from .runtime import claim_service, command, release_service, write_metadata
from .hardware import detect
from .optimization import resolve
from .rtx_policy import runtime_environment
from .speculation import plan as speculation_plan
from .host_kv import plan as host_kv_plan
from .model import native_loading
from .cuda_compat import plan as cuda_plan
from .backends import selected
from .upstream_patches import policy as patch_policy


class BackendExited(ValueError):
    """The backend process terminated unexpectedly; cleanup is required before retry."""

    reason = 'backend_exited'
    failed_phase = 'backend_failed'

    def __init__(self, message, exit_code):
        super().__init__(message)
        self.exit_code = exit_code


class GatewayExited(BackendExited):
    """A previously started API server exited without an operator stop."""

    reason = 'gateway_exited'
    failed_phase = 'gateway_failed'

    def __init__(self):
        super().__init__('API server exited while serving', None)


async def run(path):
    config = load(path)
    claim_service(config)
    stop_event = asyncio.Event()
    dashboard = None
    try:
        if config.dashboard_port is not None:
            dashboard = subprocess.Popen([sys.executable, '-m', 'budian.dashboard', str(Path(path).resolve())],
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, start_new_session=True)
        attempts = 0
        while True:
            try:
                await _run(config, path, stop_event, dashboard)
                break
            except BackendExited as exc:
                if stop_event.is_set():
                    break
                write_metadata(Path(config.state_dir) / 'last-interruption.json',
                               {'kind': exc.reason, 'exit_code': exc.exit_code,
                                'time_unix': time.time(), 'restart_attempt': attempts + 1})
                if attempts >= config.backend_restart_limit:
                    write_metadata(Path(config.state_dir) / 'health.json',
                                   {'phase': exc.failed_phase, 'reason': exc.reason,
                                    'exit_code': exc.exit_code, 'restart_attempt': attempts,
                                    'restart_limit': config.backend_restart_limit})
                    raise
                attempts += 1
                delay = min(2 ** (attempts - 1), 30)
                write_metadata(Path(config.state_dir) / 'health.json',
                               {'phase': 'recovering', 'reason': exc.reason,
                                'exit_code': exc.exit_code,
                                'restart_attempt': attempts, 'restart_limit': config.backend_restart_limit,
                                'retry_delay_seconds': delay})
                loop = asyncio.get_running_loop()
                for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                    loop.add_signal_handler(sig, stop_event.set)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=delay)
                    break
                except TimeoutError:
                    pass
    except BaseException as exc:
        state = Path(config.state_dir) / "health.json"
        # Metadata only, never exception text that could contain request data.
        try:
            previous = json.loads(state.read_text()).get("phase")
        except (OSError, ValueError, AttributeError):
            previous = None
        if previous not in {"backend_failed", "gateway_failed", "load_timeout", "dashboard_failed"}:
            write_metadata(state, {"phase": "failed", "error_type": type(exc).__name__})
        raise
    finally:
        if dashboard is not None:
            try:
                os.killpg(dashboard.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            if dashboard.poll() is None:
                try:
                    await asyncio.to_thread(dashboard.wait, timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(dashboard.pid, signal.SIGKILL)
                    await asyncio.to_thread(dashboard.wait)
        release_service(config)


async def _run(config, path, stop_event=None, dashboard=None):
    if stop_event is None:
        stop_event = asyncio.Event()
    Path(config.state_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
    # No core dump containing request buffers. Swap/system monitoring is an operator responsibility.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    backend_key = secrets.token_urlsafe(32)
    env = dict(os.environ, VLLM_API_KEY=backend_key, VLLM_LOGGING_LEVEL="ERROR", DO_NOT_TRACK="1",
               VLLM_NO_USAGE_STATS="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_SERVER_DEV_MODE="0")
    # Respect an inherited explicit opt-out; never modify the parent environment.
    engine = selected(config)
    if engine == 'mlx':
        from .apple import preflight as apple_preflight
        from .model import inspect_model
        apple = apple_preflight(config, report=inspect_model(config.repository.path))
        if apple['problems']:
            raise ValueError('; '.join(apple['problems']))
        execution = apple['execution']
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    else:
        hardware = detect()
        execution = resolve(config, hardware)
        cuda = cuda_plan(config, hardware)
        if cuda['problems']:
            raise ValueError('; '.join(cuda['problems']))
        patch = patch_policy(config, hardware)
        if patch['problems']:
            raise ValueError('; '.join(patch['problems']))
        env.update(runtime_environment(config, execution))
    env['ORYN_MTP_NONBLOCKING_D2H'] = '1' if config.mtp_nonblocking_confidence_copy else '0'
    from .av_cpu import environment as cpu_cost_environment
    env.update(cpu_cost_environment(config, execution) if engine == 'vllm' else {'ORYN_AV_CPU_COST_OPTIMIZATION': '0'})
    mtp = speculation_plan(config)
    host = host_kv_plan(config)
    native = native_loading(config.repository.path)
    env.update(mtp["environment"])
    if config.safety_backend != "disabled":
        env.update(BUDIAN_CONFIG_PATH=str(Path(path).resolve()), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    backend = None
    state = Path(config.state_dir) / "health.json"
    last_phase = None
    def health(phase):
        nonlocal last_phase
        if phase == last_phase:
            return
        metadata = {"phase": phase, "mtp_plan": mtp, 'host_kv_plan': host, 'inference_backend': engine}
        if native:
            metadata["native_loading"] = native
        write_metadata(state, metadata)
        if phase == 'ready':
            from .recovery import save_ready
            save_ready(config, execution)
        last_phase = phase
    server = None
    stopping = False
    backend_unhealthy = False
    loop = asyncio.get_running_loop()
    def signal_backend(sig):
        if backend is None:
            return
        try:
            os.killpg(backend.pid, sig)
        except ProcessLookupError:
            pass
    def terminate():
        nonlocal stopping
        stopping = True
        stop_event.set()
        if server:
            server.should_exit = True
        signal_backend(signal.SIGTERM)
    loop.add_signal_handler(signal.SIGTERM, terminate)
    loop.add_signal_handler(signal.SIGINT, terminate)
    loop.add_signal_handler(signal.SIGHUP, terminate)
    try:
        backend = subprocess.Popen(command(config, {}, execution, host=host, config_path=path), env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        health("loading")
        async with httpx.AsyncClient(trust_env=False, headers={"Authorization": f"Bearer {backend_key}"}) as client:
            deadline = time.monotonic() + config.load_timeout_seconds
            while time.monotonic() < deadline:
                if stopping:
                    health("stopping")
                    return
                if dashboard is not None and dashboard.poll() is not None:
                    health('dashboard_failed')
                    raise ValueError('monitoring panel failed to start')
                if backend.poll() is not None:
                    health("backend_failed")
                    if engine == 'vllm':
                        raise BackendExited("inference backend exited during loading", backend.returncode)
                    raise ValueError("inference backend exited during loading")
                try:
                    r = await client.get(f"http://127.0.0.1:{config.backend_port}/health", timeout=2)
                    if r.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1)
            else:
                health("load_timeout")
                raise ValueError("inference backend load timed out")
        app = create_app(config, backend_key)
        server = uvicorn.Server(uvicorn.Config(app, host=config.host, port=config.port, access_log=False,
                                             log_level="critical", timeout_graceful_shutdown=config.shutdown_timeout_seconds))
        async def watch():
            nonlocal backend_unhealthy
            monitor = httpx.AsyncClient(trust_env=False, headers={'Authorization': f'Bearer {backend_key}'}) if engine == 'mlx' else None
            failures = 0
            try:
                while backend.poll() is None:
                    if dashboard is not None and dashboard.poll() is not None:
                        backend_unhealthy = True
                        health('dashboard_failed')
                        server.should_exit = True
                        return
                    if monitor is not None:
                        try:
                            response = await monitor.get(f'http://127.0.0.1:{config.backend_port}/health', timeout=2)
                            failures = 0 if response.status_code == 200 else 3
                        except httpx.HTTPError:
                            failures += 1
                        if failures >= 3:
                            backend_unhealthy = True
                            break
                    if server.started:
                        health("ready")
                    await asyncio.sleep(1)
                health("backend_failed")
                server.should_exit = True
            except Exception:
                # A failed state/checkpoint write must not silently kill only
                # the watchdog while leaving an unmonitored service running.
                backend_unhealthy = True
                server.should_exit = True
                signal_backend(signal.SIGTERM)
            finally:
                if monitor is not None:
                    await monitor.aclose()
        watcher = asyncio.create_task(watch())
        health("binding")
        try:
            await server.serve()
            # Uvicorn restores and re-raises captured shutdown signals when
            # serve() returns; observe them before classifying an unexpected exit.
            if getattr(server, '_captured_signals', ()):
                terminate()
            # Stop readiness publication before yielding for signal callbacks.
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            if (backend_unhealthy or backend.poll() is not None) and not stopping:
                if engine == 'vllm' and backend.poll() is not None:
                    raise BackendExited("inference backend exited while serving", backend.returncode)
                raise ValueError("inference backend exited while serving")
            if not stopping:
                if server.started:
                    raise GatewayExited()
                raise ValueError('API server failed to start')
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
    finally:
        signal_backend(signal.SIGTERM)
        if backend is not None and backend.poll() is None:
            try:
                await asyncio.to_thread(backend.wait, timeout=config.shutdown_timeout_seconds)
            except subprocess.TimeoutExpired:
                signal_backend(signal.SIGKILL)
                await asyncio.to_thread(backend.wait)
        # The leader may have exited before its model worker descendants.
        signal_backend(signal.SIGKILL)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import resource
import secrets
import signal
import subprocess
import sys
import threading
import time

import httpx
import uvicorn

from .config import load
from .gateway import create_app
from .runtime import (claim_service, command, engine_environment, model_profile,
                      qwen4_precision_problems, release_service, write_metadata)
from .hardware import detect
from .optimization import resolve
from .rtx_policy import runtime_environment
from .speculation import plan as speculation_plan
from .host_kv import plan as host_kv_plan
from .model import native_loading
from .cuda_compat import plan as cuda_plan
from .backends import selected
from .error_tail import ErrorTail, drain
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


class BackendUnhealthy(BackendExited):
    reason = 'backend_unhealthy'

    def __init__(self):
        super().__init__('inference backend failed consecutive health checks', None)


def record_backend_error(state_dir, context, tail):
    """Persist a bounded, filtered backend error tail for `oryn status`."""
    text = tail.text()
    if not text:
        return
    target = Path(state_dir) / 'backend-error.log'
    try:
        write_metadata(target, {'lines': tail.lines()})
    except OSError:
        return
    context['backend_error'] = tail.last()
    context['backend_error_log'] = str(target)


class DashboardProcess:
    """A failed monitoring subprocess does not restart model inference."""
    def __init__(self, config, path, clock=time.monotonic):
        self.config, self.path, self.clock = config, path, clock
        self.child = None
        self.attempts = 0
        self.retry_at = None
        self.failure = None
        self.check()

    def check(self):
        now = self.clock()
        if self.child is not None:
            code = self.child.poll()
            if code is None:
                return
            self.child.wait()
            self.child = None
            self.failure = 'process_exited'
            self.retry_at = now + min(2 ** self.attempts, 30)
        if self.failure:
            if self.attempts >= self.config.dashboard_restart_limit or now < self.retry_at:
                return
            self.attempts += 1
        try:
            self.child = subprocess.Popen([sys.executable, '-m', 'budian.dashboard', str(Path(self.path).resolve())],
                                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, start_new_session=True)
            self.failure = None
        except OSError:
            self.failure = 'spawn_failed'
            self.retry_at = now + min(2 ** self.attempts, 30)

    def snapshot(self):
        return {'phase': 'unavailable' if self.failure else 'running',
                'reason': self.failure, 'restart_attempts': self.attempts,
                'restart_limit': self.config.dashboard_restart_limit,
                'restart_exhausted': bool(self.failure and self.attempts >= self.config.dashboard_restart_limit)}

    async def close(self):
        if self.child is None:
            return
        try:
            os.killpg(self.child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.to_thread(self.child.wait, timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await asyncio.to_thread(self.child.wait)


async def engine_context_limit(client, url, model, timeout):
    try:
        async with asyncio.timeout(timeout):
            async with client.stream('GET', f'{url}/v1/models') as response:
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(data) + len(chunk) > 64 * 1024:
                        raise ValueError('model metadata exceeds the read limit')
                    data.extend(chunk)
        models = json.loads(data)['data']
        limits = [entry['max_model_len'] for entry in models if entry['id'] == model]
        if len(limits) == 1 and type(limits[0]) is int and limits[0] > 0:
            return limits[0]
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, TimeoutError, RecursionError):
        pass
    raise ValueError('vLLM did not report the loaded context limit; use a compatible vLLM or a fixed --max-model-len')


async def run(path):
    config = load(path)
    claim_service(config)
    stop_event = asyncio.Event()
    dashboard = None
    try:
        if config.dashboard_port is not None and os.environ.get('ORYN_EXTERNAL_DASHBOARD') != '1':
            dashboard = DashboardProcess(config, path)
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
        if previous not in {"backend_failed", "gateway_failed", "load_timeout", "dashboard_failed", "context_limit_failed"}:
            write_metadata(state, {"phase": "failed", "error_type": type(exc).__name__})
        raise
    finally:
        if dashboard is not None:
            await dashboard.close()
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
        problems = execution['problems'] + qwen4_precision_problems(config, model_profile(config), execution)
        if problems:
            raise ValueError('; '.join(problems))
        cuda = cuda_plan(config, hardware)
        if cuda['problems']:
            raise ValueError('; '.join(cuda['problems']))
        patch = patch_policy(config, hardware)
        if patch['problems']:
            raise ValueError('; '.join(patch['problems']))
        env.update(runtime_environment(config, execution))
        # Build the effective engine environment here as well as at the CLI
        # boundary: a worker may be started directly or restarted by a service
        # supervisor. The preset's two strict quantization controls must win
        # over inherited values; preserve the historical inherited-first
        # behavior for unrelated recipe variables.
        for name, value in engine_environment(config).items():
            if name in ('VLLM_STRICT_QUANT_SCHEME', 'VLLM_B12X_MOE_FP4_FORCE_A16'):
                env[name] = value
            else:
                env.setdefault(name, value)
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
    error_tail = ErrorTail()
    state = Path(config.state_dir) / "health.json"
    context = {'target_tokens': config.max_model_len, 'effective_tokens': None,
               'mode': 'vllm_kv_auto_fit' if config.auto_fit_context else 'fixed'}
    from .service_profile import profile
    service_configuration = profile(config)
    service_configuration['mtp'] = {'mode': mtp['mode'], 'selection': mtp.get('selection')}
    runtime_status = {}
    last_phase = None
    last_dashboard_state = None
    def health(phase):
        nonlocal last_phase, last_dashboard_state
        panel = dashboard.snapshot() if dashboard is not None else {
            'phase': 'external' if config.dashboard_port is not None and os.environ.get('ORYN_EXTERNAL_DASHBOARD') == '1' else 'disabled'}
        if phase == last_phase and panel == last_dashboard_state:
            return
        runtime_status.update(phase=phase, dashboard=panel)
        metadata = {"phase": phase, "mtp_plan": mtp, 'host_kv_plan': host, 'inference_backend': engine,
                    'context': context, 'dashboard': panel, 'service_configuration': service_configuration}
        if native:
            metadata["native_loading"] = native
        write_metadata(state, metadata)
        if phase == 'ready' and last_phase != 'ready':
            from .recovery import save_ready
            save_ready(config, execution)
            write_metadata(Path(config.state_dir) / 'ready-status.json', {'time_unix': time.time()})
        last_phase = phase
        last_dashboard_state = panel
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
    async def stop_backend():
        nonlocal backend
        signal_backend(signal.SIGTERM)
        if backend is not None and backend.poll() is None:
            try:
                await asyncio.to_thread(backend.wait, timeout=config.shutdown_timeout_seconds)
            except subprocess.TimeoutExpired:
                signal_backend(signal.SIGKILL)
                await asyncio.to_thread(backend.wait)
        # The leader can exit before its model workers.
        signal_backend(signal.SIGKILL)
        backend = None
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
    async def launch(launch_config, deadline):
        nonlocal backend
        backend = subprocess.Popen(command(launch_config, {}, execution, host=host, config_path=path), env=env,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, start_new_session=True)
        reader = threading.Thread(target=drain, args=(backend.stderr, error_tail), daemon=True)
        reader.start()
        async with httpx.AsyncClient(trust_env=False, headers={"Authorization": f"Bearer {backend_key}"}) as client:
            url = f'http://127.0.0.1:{config.backend_port}'
            while time.monotonic() < deadline:
                if stopping:
                    health("stopping")
                    return None
                if dashboard is not None:
                    dashboard.check()
                    health(last_phase)
                if backend.poll() is not None:
                    reader.join(timeout=0.5)
                    record_backend_error(config.state_dir, context, error_tail)
                    health("backend_failed")
                    if engine == 'vllm':
                        raise BackendExited("inference backend exited during loading", backend.returncode)
                    raise ValueError("inference backend exited during loading")
                try:
                    r = await client.get(f'{url}/health', timeout=2)
                    if r.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1)
            else:
                record_backend_error(config.state_dir, context, error_tail)
                health("load_timeout")
                raise ValueError("inference backend load timed out")
            if not config.auto_fit_context:
                return config.max_model_len
            try:
                return await engine_context_limit(client, url, config.served_model_name,
                                                  min(2, max(0, deadline - time.monotonic())))
            except ValueError:
                context['reason'] = 'engine_context_unavailable'
                health('context_limit_failed')
                raise
    try:
        deadline = time.monotonic() + config.load_timeout_seconds
        health('loading')
        effective = await launch(config, deadline)
        if effective is None or stopping:
            return
        if config.auto_fit_context and effective > config.max_model_len:
            # Native -1 targets the model's own maximum. Oryn/user policy can
            # be lower. Relaunch only before readiness, after the first engine exits.
            context['initial_engine_tokens'] = effective
            health('applying_context_ceiling')
            await stop_backend()
            if stopping:
                return
            if time.monotonic() >= deadline:
                health('load_timeout')
                raise ValueError('context ceiling relaunch exceeded the startup deadline')
            effective = await launch(replace(config, auto_fit_context=False), deadline)
            if effective is None or stopping:
                return
            if effective != config.max_model_len:
                context['reason'] = 'engine_context_ceiling_mismatch'
                health('context_limit_failed')
                raise ValueError('vLLM did not apply the configured context ceiling')
        if config.auto_fit_context and config.verification_mode == 'verified' and effective != config.max_model_len:
            context['reason'] = 'verified_context_mismatch'
            health('context_limit_failed')
            raise ValueError('fitted context differs from the verified context; verify the effective limit or use standard mode')
        context['effective_tokens'] = effective
        if effective < config.max_model_len:
            context['reason'] = 'engine_model_or_kv_capacity'
        service_configuration['context']['effective_tokens'] = effective
        app = create_app(replace(config, max_model_len=effective), backend_key,
                         service_profile=service_configuration, runtime_status=runtime_status)
        server = uvicorn.Server(uvicorn.Config(app, host=config.host, port=config.port, access_log=False,
                                             log_level="critical", timeout_graceful_shutdown=config.shutdown_timeout_seconds))
        async def watch():
            nonlocal backend_unhealthy
            monitor = httpx.AsyncClient(trust_env=False, headers={'Authorization': f'Bearer {backend_key}'})
            failures = 0
            last_probe = time.monotonic()
            try:
                while backend.poll() is None:
                    if dashboard is not None:
                        dashboard.check()
                    if time.monotonic() - last_probe >= config.backend_health_interval_seconds:
                        try:
                            response = await monitor.get(f'http://127.0.0.1:{config.backend_port}/health',
                                                         timeout=config.backend_health_timeout_seconds)
                            failures = 0 if response.status_code == 200 else failures + 1
                        except httpx.HTTPError:
                            failures += 1
                        last_probe = time.monotonic()
                        if failures >= config.backend_health_failures:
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
                if backend_unhealthy and backend.poll() is None:
                    record_backend_error(config.state_dir, context, error_tail)
                    raise BackendUnhealthy()
                raise ValueError("inference backend exited while serving")
            if not stopping:
                if server.started:
                    raise GatewayExited()
                raise ValueError('API server failed to start')
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
    finally:
        await stop_backend()


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))

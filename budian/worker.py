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


async def run(path):
    config = load(path)
    claim_service(config)
    try:
        await _run(config, path)
    except BaseException as exc:
        state = Path(config.state_dir) / "health.json"
        # Metadata only, never exception text that could contain request data.
        try:
            previous = json.loads(state.read_text()).get("phase")
        except (OSError, ValueError, AttributeError):
            previous = None
        if previous not in {"backend_failed", "load_timeout"}:
            write_metadata(state, {"phase": "failed", "error_type": type(exc).__name__})
        raise
    finally:
        release_service(config)


async def _run(config, path):
    Path(config.state_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
    # No core dump containing request buffers. Swap/system monitoring is an operator responsibility.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    backend_key = secrets.token_urlsafe(32)
    env = dict(os.environ, VLLM_API_KEY=backend_key, VLLM_LOGGING_LEVEL="ERROR", DO_NOT_TRACK="1",
               VLLM_NO_USAGE_STATS="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_SERVER_DEV_MODE="0")
    # Respect an inherited explicit opt-out; never modify the parent environment.
    hardware = detect()
    execution = resolve(config, hardware)
    cuda = cuda_plan(config, hardware)
    if cuda['problems']:
        raise ValueError('; '.join(cuda['problems']))
    env.update(runtime_environment(config, execution))
    mtp = speculation_plan(config)
    host = host_kv_plan(config)
    native = native_loading(config.repository.path)
    env.update(mtp["environment"])
    if config.safety_backend != "disabled":
        env.update(BUDIAN_CONFIG_PATH=str(Path(path).resolve()), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    backend = None
    state = Path(config.state_dir) / "health.json"
    def health(phase):
        metadata = {"phase": phase, "mtp_plan": mtp, 'host_kv_plan': host}
        if native:
            metadata["native_loading"] = native
        write_metadata(state, metadata)
    server = None
    stopping = False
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
        if server:
            server.should_exit = True
        signal_backend(signal.SIGTERM)
    loop.add_signal_handler(signal.SIGTERM, terminate)
    loop.add_signal_handler(signal.SIGINT, terminate)
    loop.add_signal_handler(signal.SIGHUP, terminate)
    try:
        backend = subprocess.Popen(command(config, {}, execution, host=host), env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        health("loading")
        async with httpx.AsyncClient(trust_env=False, headers={"Authorization": f"Bearer {backend_key}"}) as client:
            deadline = time.monotonic() + config.load_timeout_seconds
            while time.monotonic() < deadline:
                if stopping:
                    health("stopping")
                    return
                if backend.poll() is not None:
                    health("backend_failed")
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
            while backend.poll() is None:
                if server.started:
                    health("ready")
                await asyncio.sleep(1)
            health("backend_failed")
            server.should_exit = True
        watcher = asyncio.create_task(watch())
        health("binding")
        try:
            await server.serve()
            if backend.poll() is not None and not stopping:
                raise ValueError("inference backend exited while serving")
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

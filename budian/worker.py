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
from .runtime import command


async def run(path):
    config = load(path)
    Path(config.state_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
    # No core dump containing request buffers. Swap/system monitoring is an operator responsibility.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    backend_key = secrets.token_urlsafe(32)
    env = dict(os.environ, VLLM_API_KEY=backend_key, VLLM_LOGGING_LEVEL="ERROR", DO_NOT_TRACK="1",
               VLLM_NO_USAGE_STATS="1", HF_HUB_DISABLE_TELEMETRY="1")
    if config.safety_backend != "disabled":
        env.update(BUDIAN_CONFIG_PATH=str(Path(path).resolve()), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    backend = subprocess.Popen(command(config, {}), env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    state = Path(config.state_dir) / "health.json"
    def health(phase):
        state.write_text(json.dumps({"phase": phase}))
    server = None
    loop = asyncio.get_running_loop()
    def terminate():
        if server:
            server.should_exit = True
        if backend.poll() is None:
            backend.terminate()
    loop.add_signal_handler(signal.SIGTERM, terminate)
    loop.add_signal_handler(signal.SIGINT, terminate)
    try:
        health("loading")
        async with httpx.AsyncClient(trust_env=False, headers={"Authorization": f"Bearer {backend_key}"}) as client:
            deadline = time.monotonic() + config.load_timeout_seconds
            while time.monotonic() < deadline:
                if backend.poll() is not None:
                    health("backend_failed")
                    return
                try:
                    r = await client.get(f"http://127.0.0.1:{config.backend_port}/health", timeout=2)
                    if r.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1)
            else:
                health("load_timeout")
                return
        app = create_app(config, backend_key)
        server = uvicorn.Server(uvicorn.Config(app, host=config.host, port=config.port, access_log=False,
                                             log_level="critical", timeout_graceful_shutdown=config.shutdown_timeout_seconds))
        async def watch():
            while backend.poll() is None:
                await asyncio.sleep(1)
            health("backend_failed")
            server.should_exit = True
        watcher = asyncio.create_task(watch())
        health("ready")
        try:
            await server.serve()
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
    finally:
        if backend.poll() is None:
            backend.terminate()
            try:
                await asyncio.to_thread(backend.wait, timeout=20)
            except subprocess.TimeoutExpired:
                backend.kill()
                await asyncio.to_thread(backend.wait)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))

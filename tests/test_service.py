"""Real process/socket test with a clearly synthetic vLLM stand-in; never GPU validation."""
import os
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch, MagicMock

import httpx

from budian.config import CONTEXT_LIMIT, Config, load
from budian.runtime import claim_service, release_service, start, status, stop, write_metadata
from budian.recovery import save_ready, read_ready, restore


class RecoveryTests(unittest.TestCase):
    def test_monitor_restart_budget_and_spawn_failures_are_bounded(self):
        from budian.worker import DashboardProcess
        for limit in (0, 2):
            with self.subTest(limit=limit), patch('budian.worker.subprocess.Popen', side_effect=OSError('unavailable')) as spawn:
                now = [0]
                monitor = DashboardProcess(Config(dashboard_restart_limit=limit), 'config.json', clock=lambda: now[0])
                for tick in range(30):
                    now[0] = tick
                    monitor.check()
                self.assertEqual(spawn.call_count, limit + 1)
                self.assertTrue(monitor.snapshot()['restart_exhausted'])
                self.assertEqual(monitor.snapshot()['reason'], 'spawn_failed')

    def test_release_publishes_stopped_state_before_removing_service_record(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(state_dir=directory)
            claim_service(config)
            state = Path(directory)
            write_metadata(state / 'health.json', {'phase': 'ready'})
            def observe(path, value):
                self.assertTrue((state / 'service.json').exists())
                self.assertTrue(status(config)['running'])
                return write_metadata(path, value)
            with patch('budian.runtime.write_metadata', side_effect=observe):
                release_service(config)
            self.assertFalse(status(config)['running'])
            self.assertEqual(status(config)['phase'], 'stopped')

    def test_last_ready_is_hashed_private_config_and_restore_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c = Config(state_dir=directory)
            with patch.dict(os.environ, BUDIAN_API_KEY='secret-must-not-be-persisted'):
                save_ready(c, {'signature':'test-signature','selected_gpus':[]})
            raw = (root/'last-ready.json').read_text()
            self.assertNotIn('secret-must-not-be-persisted', raw)
            restored, record = read_ready(c)
            self.assertEqual(restored.max_model_len, c.max_model_len)
            self.assertFalse(record['hardware_performance_verified'])
            output = root/'restored.json'
            self.assertFalse(restore(c, output)['service_restarted'])
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                restore(c, output)
            self.assertEqual(output.read_bytes(), before)
            value = json.loads(raw)
            value['config']['max_model_len'] = 1
            (root/'last-ready.json').write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                read_ready(c)


FAKE_BACKEND = '''
import argparse, asyncio, os, json, sys
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn
p=argparse.ArgumentParser()
p.add_argument('--port',type=int)
p.add_argument('--max-model-len',type=int)
p.add_argument('--served-model-name',default='budian')
a,_=p.parse_known_args()
if os.environ.get('ORYN_MTP_TEST_REPORT'):
 def flag(name): return sys.argv[sys.argv.index(name)+1]
 Path(os.environ['ORYN_MTP_TEST_REPORT']).write_text(json.dumps({
  'spec':json.loads(flag('--speculative-config')), 'compilation':json.loads(flag('--compilation-config')),
  'runner':os.environ.get('VLLM_USE_V2_MODEL_RUNNER'),
  'development_mode':os.environ.get('VLLM_SERVER_DEV_MODE'),
  'profile':os.environ.get('VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN')}))
app=FastAPI()
@app.get('/health')
async def health(): return {'synthetic':True}
@app.get('/v1/models')
async def models(r:Request):
 if r.headers.get('authorization') != 'Bearer '+os.environ['VLLM_API_KEY']:
  return JSONResponse({},status_code=401)
 limit=int(os.environ['ORYN_TEST_NATIVE_FIT']) if a.max_model_len == -1 else a.max_model_len
 return {'data':[{'id':a.served_model_name,'max_model_len':limit}]}
@app.post('/v1/chat/completions')
async def completion(r:Request):
 if r.headers.get('authorization') != 'Bearer '+os.environ['VLLM_API_KEY']:
  return JSONResponse({},status_code=401)
 b=await r.json()
 if b.get('stream'):
  async def chunks():
   yield 'data: {"choices":[{"delta":{"content":"synthetic"}}]}\\n\\n'
   if any(m.get('role')=='user' and m.get('content')=='hold' for m in b['messages']): await asyncio.sleep(60)
   yield 'data: [DONE]\\n\\n'
  return StreamingResponse(chunks(),media_type='text/event-stream')
 return {'choices':[{'message':{'content':'synthetic backend; no model inference'}}]}
uvicorn.run(app,host='127.0.0.1',port=a.port,access_log=False,log_level='critical')
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ProcessTests(unittest.TestCase):
    def test_worker_keeps_strict_nvfp4_environment_across_context_relaunch(self):
        from test_qwen4_serve import qwen4_config
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for suffix in ('vllm', 'vllm/entrypoints', 'vllm/entrypoints/openai'):
                folder = root / suffix
                folder.mkdir(exist_ok=True)
                (folder / '__init__.py').write_text('')
            capture = ("a,_=p.parse_known_args()\n"
                       "with open(os.environ['ORYN_TEST_ENGINE_ENV'], 'a') as stream:\n"
                       " stream.write(json.dumps([os.environ.get('VLLM_STRICT_QUANT_SCHEME'), "
                       "os.environ.get('VLLM_B12X_MOE_FP4_FORCE_A16'), "
                       "os.environ.get('VLLM_USE_RUST_FRONTEND')])+'\\n')")
            (root / 'vllm/entrypoints/openai/api_server.py').write_text(
                FAKE_BACKEND.replace('a,_=p.parse_known_args()', capture))
            model = root / 'model'
            qwen4_config(model)
            document = json.loads((model / 'config.json').read_text())
            document['text_config']['ple_embedding_dtype'] = 'nvfp4'
            document['quantization_config'] = {
                'quant_method': 'modelopt', 'quantization': {'quant_algo': 'NVFP4'}}
            (model / 'config.json').write_text(json.dumps(document))
            config = Config(port=free_port(), backend_port=free_port(), state_dir=str(root / 'state'),
                            dashboard_port=None, load_timeout_seconds=20, shutdown_timeout_seconds=3,
                            auto_fit_context=True, max_model_len=CONTEXT_LIMIT)
            while config.port == config.backend_port:
                config.backend_port = free_port()
            config.repository.path = str(model)
            path = root / 'config.json'
            config.save(path)
            captured = root / 'engine-env.jsonl'
            env = {**os.environ, 'PYTHONPATH': str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                   'BUDIAN_API_KEY': 'fixture-key', 'ORYN_TEST_NATIVE_FIT': str(CONTEXT_LIMIT + 1024),
                   'ORYN_TEST_ENGINE_ENV': str(captured), 'VLLM_STRICT_QUANT_SCHEME': '0',
                   'VLLM_B12X_MOE_FP4_FORCE_A16': '1', 'VLLM_USE_RUST_FRONTEND': '0'}
            with subprocess.Popen([sys.executable, '-m', 'budian.worker', str(path)], env=env,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE, start_new_session=True) as worker:
                try:
                    deadline = time.monotonic() + 25
                    while time.monotonic() < deadline and worker.poll() is None:
                        if status(config).get('phase') == 'ready':
                            break
                        time.sleep(.1)
                    else:
                        self.fail(f'worker did not become ready: {status(config)}')
                    self.assertEqual([json.loads(line) for line in captured.read_text().splitlines()],
                                     [['1', '0', '0'], ['1', '0', '0']])
                    self.assertTrue(stop(config)['stop_requested'])
                    self.assertEqual(worker.wait(timeout=10), 0)
                finally:
                    if worker.poll() is None:
                        worker.terminate()
                        worker.wait(timeout=10)

    def test_consecutive_unhealthy_responses_restart_a_live_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for suffix in ('vllm', 'vllm/entrypoints', 'vllm/entrypoints/openai'):
                folder = root / suffix
                folder.mkdir(exist_ok=True)
                (folder / '__init__.py').write_text('')
            source = FAKE_BACKEND.replace("a,_=p.parse_known_args()", "a,_=p.parse_known_args()\n"
                "marker=Path(os.environ['ORYN_HEALTH_TEST_MARKER'])\n"
                "marker.write_text(marker.read_text()+'x' if marker.exists() else 'x')")
            source = source.replace("async def health(): return {'synthetic':True}",
                "async def health():\n"
                " if marker.read_text() == 'x' and marker.with_suffix('.fail').exists():\n"
                "  return JSONResponse({},status_code=503)\n"
                " return {'synthetic':True}")
            (root / 'vllm/entrypoints/openai/api_server.py').write_text(source)
            marker = root / 'attempts'
            ports = set()
            while len(ports) < 2:
                ports.add(free_port())
            api, backend = ports
            config = Config(port=api, backend_port=backend, dashboard_port=None, state_dir=str(root / 'state'),
                            load_timeout_seconds=10, shutdown_timeout_seconds=2, backend_restart_limit=1,
                            backend_health_interval_seconds=.1, backend_health_failures=2)
            path = root / 'config.json'
            config.save(path)
            env = {**os.environ, 'PYTHONPATH': str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                   'BUDIAN_API_KEY': 'fixture-key', 'ORYN_HEALTH_TEST_MARKER': str(marker)}
            with subprocess.Popen([sys.executable, '-m', 'budian.worker', str(path)], env=env,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE, start_new_session=True) as worker:
                try:
                    deadline = time.monotonic() + 15
                    while status(config).get('phase') != 'ready' and worker.poll() is None and time.monotonic() < deadline:
                        time.sleep(.1)
                    self.assertEqual(status(config).get('phase'), 'ready')
                    marker.with_suffix('.fail').touch()
                    deadline = time.monotonic() + 18
                    while time.monotonic() < deadline and worker.poll() is None:
                        if marker.read_text() == 'xx' and status(config).get('phase') == 'ready':
                            break
                        time.sleep(.1)
                    else:
                        self.fail(f'live backend was not recovered: {status(config)}')
                    event = json.loads((root / 'state/last-interruption.json').read_text())
                    self.assertEqual(event['kind'], 'backend_unhealthy')
                    self.assertIsNone(event['exit_code'])
                    self.assertTrue(stop(config)['stop_requested'])
                    self.assertEqual(worker.wait(timeout=10), 0)
                finally:
                    if worker.poll() is None:
                        worker.terminate()
                        try:
                            worker.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(worker.pid, signal.SIGKILL)
                            worker.wait(timeout=5)

    def test_monitor_restart_keeps_the_loaded_backend_and_api(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for suffix in ('vllm', 'vllm/entrypoints', 'vllm/entrypoints/openai'):
                folder = root / suffix
                folder.mkdir(exist_ok=True)
                (folder / '__init__.py').write_text('')
            (root / 'vllm/entrypoints/openai/api_server.py').write_text(FAKE_BACKEND)
            ports = set()
            while len(ports) < 3:
                ports.add(free_port())
            api, backend_port, monitor = ports
            config = Config(port=api, backend_port=backend_port, dashboard_port=monitor,
                            state_dir=str(root / 'state'), load_timeout_seconds=15, shutdown_timeout_seconds=2)
            path = root / 'config.json'
            config.save(path)
            env = {**os.environ, 'PYTHONPATH': str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                   'BUDIAN_API_KEY': 'fixture-key'}
            with subprocess.Popen([sys.executable, '-m', 'budian.worker', str(path)], env=env,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE, start_new_session=True) as worker:
                def children():
                    result = {}
                    for entry in Path('/proc').iterdir():
                        if not entry.name.isdigit():
                            continue
                        try:
                            parent = int((entry / 'stat').read_text().rsplit(')', 1)[1].split()[1])
                            if parent == worker.pid:
                                result[int(entry.name)] = (entry / 'cmdline').read_bytes()
                        except (OSError, IndexError, ValueError):
                            continue
                    return result
                try:
                    deadline = time.monotonic() + 20
                    while status(config).get('phase') != 'ready' and worker.poll() is None and time.monotonic() < deadline:
                        time.sleep(.1)
                    self.assertEqual(status(config).get('phase'), 'ready')
                    before = children()
                    panel = next(pid for pid, cmd in before.items() if b'budian.dashboard' in cmd)
                    backend = next(pid for pid, cmd in before.items() if b'vllm.entrypoints' in cmd)
                    os.kill(panel, signal.SIGKILL)
                    deadline = time.monotonic() + 12
                    with httpx.Client(trust_env=False, timeout=2) as client:
                        while time.monotonic() < deadline:
                            self.assertEqual(client.get(f'http://127.0.0.1:{api}/health').status_code, 200)
                            try:
                                response = client.get(f'http://127.0.0.1:{monitor}/api/status')
                                if response.status_code == 200 and response.json()['service'] == 'available':
                                    break
                            except httpx.HTTPError:
                                pass
                            time.sleep(.2)
                        else:
                            self.fail('monitor did not recover')
                    after = children()
                    self.assertIn(backend, after)
                    self.assertNotIn(panel, after)
                    self.assertFalse((root / 'state/last-interruption.json').exists())
                    self.assertEqual(status(config)['dashboard']['restart_attempts'], 1)
                    with httpx.Client(trust_env=False, timeout=2) as client:
                        response = client.get(f'http://127.0.0.1:{api}/v1/oryn/status',
                                              headers={'Authorization': 'Bearer fixture-key'})
                        self.assertEqual(response.json()['supervisor']['dashboard']['restart_attempts'], 1)
                    self.assertTrue(stop(config)['stop_requested'])
                    self.assertEqual(worker.wait(timeout=10), 0)
                finally:
                    if worker.poll() is None:
                        worker.terminate()
                        try:
                            worker.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(worker.pid, signal.SIGKILL)
                            worker.wait(timeout=5)

    def test_auto_context_reports_loaded_limit_in_worker_and_gateway(self):
        for native in (CONTEXT_LIMIT, 96_000, CONTEXT_LIMIT + 1024, 0):
            with self.subTest(native=native), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for suffix in ('vllm', 'vllm/entrypoints', 'vllm/entrypoints/openai'):
                    folder = root / suffix
                    folder.mkdir(exist_ok=True)
                    (folder / '__init__.py').write_text('')
                (root / 'vllm/entrypoints/openai/api_server.py').write_text(FAKE_BACKEND)
                config = Config(port=free_port(), backend_port=free_port(), state_dir=str(root / 'state'),
                                dashboard_port=None, load_timeout_seconds=15, shutdown_timeout_seconds=3,
                                auto_fit_context=True, max_model_len=CONTEXT_LIMIT)
                while config.port == config.backend_port:
                    config.backend_port = free_port()
                path = root / 'config.json'
                config.save(path)
                env = {**os.environ, 'PYTHONPATH': str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                       'BUDIAN_API_KEY': 'fixture-key', 'ORYN_TEST_NATIVE_FIT': str(native)}
                with subprocess.Popen([sys.executable, '-m', 'budian.worker', str(path)], env=env,
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, start_new_session=True) as worker:
                    try:
                        if native == 0:
                            self.assertNotEqual(worker.wait(timeout=20), 0)
                            self.assertEqual(status(config)['phase'], 'context_limit_failed')
                            continue
                        deadline = time.monotonic() + 20
                        while time.monotonic() < deadline and worker.poll() is None:
                            if status(config).get('phase') == 'ready':
                                break
                            time.sleep(.1)
                        else:
                            self.fail(f'fitted worker did not start: {status(config)}')
                        effective = min(native, CONTEXT_LIMIT)
                        self.assertEqual(status(config)['context']['effective_tokens'], effective)
                        if native > CONTEXT_LIMIT:
                            self.assertEqual(status(config)['context']['initial_engine_tokens'], native)
                        with httpx.Client(base_url=f'http://127.0.0.1:{config.port}', trust_env=False,
                                         headers={'Authorization': 'Bearer fixture-key'}) as client:
                            self.assertEqual(client.get('/v1/models').json()['data'][0]['max_model_len'], effective)
                            self.assertEqual(client.get('/v1/oryn/status').json()['context_hard_limit'], effective)
                        self.assertEqual(load(path).max_model_len, CONTEXT_LIMIT)
                        self.assertTrue(load(path).auto_fit_context)
                        self.assertTrue(stop(config)['stop_requested'])
                        self.assertEqual(worker.wait(timeout=10), 0)
                    finally:
                        if worker.poll() is None:
                            worker.terminate()
                            try:
                                worker.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(worker.pid, signal.SIGKILL)
                                worker.wait(timeout=5)

    def test_unexpected_started_gateway_exit_restarts_with_same_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for suffix in ('vllm', 'vllm/entrypoints', 'vllm/entrypoints/openai'):
                folder = root / suffix
                folder.mkdir(exist_ok=True)
                (folder / '__init__.py').write_text('')
            (root / 'vllm/entrypoints/openai/api_server.py').write_text(FAKE_BACKEND)
            marker = root / 'gateway-exited-once'
            config = Config(port=free_port(), backend_port=free_port(), state_dir=str(root / 'state'),
                            dashboard_port=None, load_timeout_seconds=15, shutdown_timeout_seconds=3,
                            backend_restart_limit=1)
            while config.port == config.backend_port:
                config.backend_port = free_port()
            path = root / 'config.json'
            config.save(path)
            script = '''import asyncio,sys,uvicorn
from pathlib import Path
from budian.worker import run
original=uvicorn.Server.serve
async def serve(self,*args,**kwargs):
 marker=Path(sys.argv[2])
 if not marker.exists():
  marker.write_text('once')
  self.started=True
  return
 return await original(self,*args,**kwargs)
uvicorn.Server.serve=serve
asyncio.run(run(sys.argv[1]))
'''
            env = {**os.environ, 'PYTHONPATH': str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                   'BUDIAN_API_KEY': 'fixture-key'}
            worker = subprocess.Popen([sys.executable, '-c', script, str(path), str(marker)], env=env,
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                      start_new_session=True)
            try:
                deadline = time.monotonic() + 25
                while time.monotonic() < deadline:
                    if ((root / 'state/last-interruption.json').exists() and
                            status(config).get('phase') == 'ready'):
                        break
                    if worker.poll() is not None:
                        self.fail(f'worker exited unexpectedly: {worker.stderr.read().decode()[-1500:]}')
                    time.sleep(.1)
                else:
                    self.fail(f'gateway did not recover: {status(config)}')
                event = json.loads((root / 'state/last-interruption.json').read_text())
                self.assertEqual(event['kind'], 'gateway_exited')
                self.assertIsNone(event['exit_code'])
                self.assertEqual(event['restart_attempt'], 1)
                with httpx.Client(trust_env=False, timeout=5) as client:
                    self.assertEqual(client.get(f'http://127.0.0.1:{config.port}/health').status_code, 200)
                self.assertTrue(stop(config)['stop_requested'])
                worker.wait(timeout=10)
                self.assertEqual(worker.returncode, 0)
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(worker.pid, signal.SIGKILL)
                        worker.wait(timeout=5)
                worker.stderr.close()

    def test_restart_budget_exhaustion_and_stop_during_backoff(self):
        for stop_early in (False, True):
            with self.subTest(stop_early=stop_early), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for suffix in ('vllm', 'vllm/entrypoints', 'vllm/entrypoints/openai'):
                    folder = root / suffix
                    folder.mkdir(exist_ok=True)
                    (folder / '__init__.py').write_text('')
                marker = root / 'attempts'
                (root / 'vllm/entrypoints/openai/api_server.py').write_text(
                    "import os\nfrom pathlib import Path\n"
                    "p=Path(os.environ['ORYN_RESTART_MARKER'])\n"
                    "p.write_text(p.read_text()+'x' if p.exists() else 'x')\n"
                    "raise SystemExit(17)\n")
                config = Config(port=free_port(), backend_port=free_port(), state_dir=str(root / 'state'),
                                load_timeout_seconds=4, shutdown_timeout_seconds=1,
                                backend_restart_limit=1 if not stop_early else 3)
                while config.port == config.backend_port:
                    config.backend_port = free_port()
                path = root / 'config.json'
                config.save(path)
                config = load(path)
                env = {'PYTHONPATH': str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                       'BUDIAN_API_KEY': 'fixture-key', 'ORYN_RESTART_MARKER': str(marker)}
                try:
                    with patch.dict(os.environ, env), patch('budian.runtime.preflight', return_value={'ready': True}):
                        start(config, path)
                    deadline = time.monotonic() + 12
                    if stop_early:
                        while status(config).get('phase') != 'recovering' and time.monotonic() < deadline:
                            time.sleep(.02)
                        self.assertEqual(status(config).get('phase'), 'recovering')
                        self.assertTrue(stop(config)['stop_requested'])
                    while status(config)['running'] and time.monotonic() < deadline:
                        time.sleep(.05)
                    self.assertFalse(status(config)['running'])
                    self.assertEqual(marker.read_text(), 'x' if stop_early else 'xx')
                    if not stop_early:
                        self.assertEqual(status(config)['phase'], 'backend_failed')
                        self.assertEqual(status(config)['exit_code'], 17)
                finally:
                    stop(config)

    def test_vllm_backend_exit_is_restarted_with_same_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for suffix in ('vllm', 'vllm/entrypoints', 'vllm/entrypoints/openai'):
                folder = root / suffix
                folder.mkdir(exist_ok=True)
                (folder / '__init__.py').write_text('')
            marker = root / 'first-attempt'
            script = ("import os,sys\nfrom pathlib import Path\n"
                      "p=Path(os.environ['ORYN_RESTART_MARKER'])\n"
                      "if not p.exists():\n p.write_text('first')\n sys.exit(17)\n" + FAKE_BACKEND)
            (root / 'vllm/entrypoints/openai/api_server.py').write_text(script)
            config = Config(port=free_port(), backend_port=free_port(), state_dir=str(root / 'state'),
                            load_timeout_seconds=15, shutdown_timeout_seconds=3, backend_restart_limit=1)
            while config.port == config.backend_port:
                config.backend_port = free_port()
            path = root / 'config.json'
            config.save(path)
            config = load(path)
            env = {'PYTHONPATH': str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                   'BUDIAN_API_KEY': 'fixture-key', 'ORYN_RESTART_MARKER': str(marker)}
            try:
                with patch.dict(os.environ, env), patch('budian.runtime.preflight', return_value={'ready': True}):
                    launched = start(config, path)
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    if status(config).get('phase') == 'ready':
                        break
                    time.sleep(.1)
                else:
                    self.fail(f'backend did not recover: {status(config)}')
                self.assertTrue(marker.exists())
                self.assertEqual(status(config)['pid'], launched['pid'])
                interruption = json.loads((root / 'state/last-interruption.json').read_text())
                self.assertEqual(interruption['kind'], 'backend_exited')
                self.assertEqual(interruption['exit_code'], 17)
                self.assertEqual(interruption['restart_attempt'], 1)
                with httpx.Client(trust_env=False, timeout=5) as client:
                    self.assertEqual(client.get(f'http://127.0.0.1:{config.port}/health').status_code, 200)
                self.assertEqual(load(path).backend_port, config.backend_port)
            finally:
                stop(config)
                deadline = time.monotonic() + 5
                while status(config)['running'] and time.monotonic() < deadline:
                    time.sleep(.1)

    def test_mlx_unhealthy_backend_stops_supervisor_without_hardware_claim(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            fixture(root)
            backend=root/'synthetic_backend.py'
            backend.write_text('import time\nborn=time.monotonic()\n'+FAKE_BACKEND.replace(
                "return {'synthetic':True}","return JSONResponse({'synthetic':True},status_code=503 if time.monotonic()-born>2 else 200)"))
            config=Config(inference_backend='mlx',activation_dtype='auto',enable_auto_tool_choice=False,
                          max_num_seqs=1,state_dir=str(root/'state'),port=free_port(),backend_port=free_port(),
                          shutdown_timeout_seconds=1,load_timeout_seconds=10,
                          backend_restart_limit=0,backend_health_interval_seconds=1)
            while config.port==config.backend_port:config.backend_port=free_port()
            config.repository.path=str(root)
            # Keep the model's own config separate from the service configuration.
            path=root/'service-config.json'
            config.save(path)
            script=("import asyncio,sys; from unittest.mock import patch; from budian.worker import run; "
                    "report={'problems':[],'execution':{'backend':'mlx','options':{},'selected_gpus':[]}}; "
                    "a=patch('budian.apple.preflight',return_value=report); a.start(); "
                    "b=patch('budian.worker.command',return_value=[sys.executable,sys.argv[2],'--port',sys.argv[3]]); b.start(); "
                    "asyncio.run(run(sys.argv[1]))")
            with subprocess.Popen([sys.executable,'-c',script,str(path),str(backend),str(config.backend_port)],
                                  env={**os.environ,'BUDIAN_API_KEY':'fixture-key'},
                                  stdout=subprocess.PIPE,stderr=subprocess.PIPE) as worker:
                try:
                    _, errors = worker.communicate(timeout=20)
                    self.assertNotEqual(worker.returncode,0)
                    self.assertEqual(status(config)['phase'],'backend_failed',errors.decode()[-500:])
                finally:
                    if worker.poll() is None:
                        stop(config)
                        worker.wait(timeout=10)
            self.assertFalse(status(config)['running'])

    def test_record_write_failure_reaps_the_new_supervisor(self):
        with tempfile.TemporaryDirectory() as d:
            c = Config(state_dir=d)
            child = MagicMock(pid=12345)
            def write(path, value):
                if Path(path).name == 'service.json':
                    raise OSError('synthetic disk full')
            with patch.dict(os.environ, {'BUDIAN_API_KEY': 'test'}), \
                 patch('budian.runtime.preflight', return_value={'ready': True}), \
                 patch('budian.runtime.process_ticks', return_value='123'), \
                 patch('budian.runtime.subprocess.Popen', return_value=child), \
                 patch('budian.runtime.write_metadata', side_effect=write):
                with self.assertRaises(OSError):
                    start(c, Path(d) / 'config.json')
            child.terminate.assert_called_once()
            child.wait.assert_called_once_with(timeout=3)

    def test_state_publication_preserves_previous_generation_on_failure(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "health.json"
            write_metadata(path, {"phase": "ready"})
            before = path.read_bytes()
            with patch("budian.runtime.os.replace", side_effect=OSError("synthetic disk failure")):
                with self.assertRaises(OSError):
                    write_metadata(path, {"phase": "stopping"})
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(list(Path(d).glob(".oryn-state-*")))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_service_lifecycle_stream_cancel_and_zdr(self):
        self.check_lifecycle(foreground=False)

    def test_foreground_serve_is_visible_and_stoppable(self):
        self.check_lifecycle(foreground=True)

    def test_mtp_native_configuration_reaches_backend_process(self):
        self.check_lifecycle(foreground=False, mtp=True)

    def check_lifecycle(self, foreground, mtp=False):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for suffix in ("vllm", "vllm/entrypoints", "vllm/entrypoints/openai"):
                folder = root / suffix
                folder.mkdir(exist_ok=True)
                (folder / "__init__.py").write_text("")
            (root / "vllm/entrypoints/openai/api_server.py").write_text(FAKE_BACKEND)
            c = Config(port=free_port(), backend_port=free_port(), state_dir=str(root / "state"),
                       dashboard_port=free_port(),
                       mtp_enabled=mtp, mtp_draft_tokens=4 if mtp else 1,
                       max_num_seqs=1, load_timeout_seconds=15, shutdown_timeout_seconds=3,
                       admission_queue_timeout_seconds=.05)
            while c.port == c.backend_port:
                c.backend_port = free_port()
            while c.dashboard_port in (c.port, c.backend_port):
                c.dashboard_port = free_port()
            path = root / "config.json"
            c.save(path)
            c = load(path)
            env = {"PYTHONPATH": str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                   "BUDIAN_API_KEY": "process-test-key", "VLLM_SERVER_DEV_MODE": "1"}
            if mtp:
                env["ORYN_MTP_TEST_REPORT"] = str(root / "backend-plan.json")
            pid = None
            foreground_process = None
            try:
                # CPU fixture only: production preflight remains strict and is tested separately.
                if foreground:
                    script = ("from unittest.mock import patch; from budian.cli import main; "
                              "fake={'ready':True,'verification_status':'unverified','warnings':[]}; "
                              "ctx=patch('budian.cli.preflight',return_value=fake); ctx.start(); main()")
                    foreground_process = subprocess.Popen(
                        [sys.executable, "-c", script, "--config", str(path), "serve", str(root)],
                        env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                    pid = foreground_process.pid
                    deadline = time.monotonic() + 5
                    while not status(c)["running"] and time.monotonic() < deadline:
                        time.sleep(0.05)
                    launched = status(c)
                    self.assertEqual(launched.get("pid"), pid)
                else:
                    with patch.dict(os.environ, env), patch("budian.runtime.preflight", return_value={"ready": True}):
                        launched = start(c, path)
                        pid = launched["pid"]
                self.assertTrue(launched["running"])
                base = f"http://127.0.0.1:{c.port}"
                with httpx.Client(base_url=base, trust_env=False, timeout=5,
                                  headers={"Authorization": "Bearer process-test-key"}) as client:
                    deadline = time.monotonic() + 15
                    while time.monotonic() < deadline:
                        try:
                            if client.get("/health").status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        time.sleep(0.1)
                    else:
                        self.fail(f"synthetic service failed to become ready: {status(c)}")
                    if mtp:
                        observed = json.loads((root / "backend-plan.json").read_text())
                        self.assertEqual(observed["spec"], {"method": "mtp", "num_speculative_tokens": 4, "enable_adaptive_verification": True})
                        self.assertEqual(observed["compilation"], {"cudagraph_mode": "FULL_AND_PIECEWISE"})
                        # The pinned vLLM removed VLLM_USE_V2_MODEL_RUNNER; Oryn no
                        # longer emits it, so the backend must see it unset.
                        self.assertIsNone(observed["runner"])
                        self.assertEqual(observed["development_mode"], "0")
                        self.assertEqual(observed["profile"], "8192")
                        self.assertEqual(status(c)["mtp_plan"]["mode"], "adaptive")
                    body = {"messages": [{"role": "user", "content": "private-process-fixture"}]}
                    panel = f'http://127.0.0.1:{c.dashboard_port}'
                    self.assertEqual(client.get(panel + '/').status_code, 200)
                    self.assertEqual(client.get(panel + '/api/status', headers={'Authorization': 'Bearer wrong'}).status_code, 200)
                    self.assertEqual(client.get(panel + '/api/status').json()['service'], 'available')
                    self.assertEqual(client.post("/v1/chat/completions", json=body).status_code, 200)
                    if foreground:
                        before = path.read_bytes()
                        duplicate_cli = subprocess.run([sys.executable, "-c", script, "--config", str(path),
                                                        "serve", str(root), "--port", str(free_port())],
                                                       env={**os.environ, **env}, capture_output=True, timeout=10)
                        self.assertEqual(duplicate_cli.returncode, 2)
                        self.assertEqual(path.read_bytes(), before)
                        duplicate = subprocess.run([sys.executable, "-m", "budian.worker", str(path)],
                                                   env={**os.environ, **env}, capture_output=True, timeout=5)
                        self.assertNotEqual(duplicate.returncode, 0)
                        self.assertEqual(status(c)["pid"], pid)
                        self.assertEqual(client.post("/v1/chat/completions", json=body).status_code, 200)
                    self.assertEqual(client.get("/v1/models", headers={"Authorization": "Bearer bad"}).status_code, 401)
                    with client.stream("POST", "/v1/chat/completions", json={"messages": [{"role":"user","content":"hold"}], "stream":True}) as response:
                        self.assertEqual(response.status_code, 200)
                        lines = response.iter_lines()
                        self.assertIn("synthetic", next(lines))
                        self.assertEqual(client.post("/v1/chat/completions", json=body).status_code, 429)
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        if client.post("/v1/chat/completions", json=body).status_code == 200:
                            break
                        time.sleep(0.1)
                    else:
                        self.fail("stream disconnect leaked admission slot")
                self.assertFalse((Path(c.state_dir) / "requests.jsonl").exists())
                for p in Path(c.state_dir).iterdir():
                    self.assertNotIn("private-process-fixture", p.read_text())
                self.assertTrue(stop(c)["stop_requested"])
                deadline = time.monotonic() + 10
                while status(c)["running"] and time.monotonic() < deadline:
                    time.sleep(0.1)
                self.assertFalse(status(c)["running"])
                if foreground_process:
                    self.assertEqual(foreground_process.wait(timeout=5), 0)
            finally:
                if pid and status(c)["running"]:
                    os.killpg(pid, signal.SIGKILL)
                    try:
                        os.waitpid(pid, 0)
                    except ChildProcessError:
                        pass
                if foreground_process:
                    if foreground_process.poll() is None:
                        foreground_process.kill()
                    foreground_process.wait(timeout=5)

    def test_corrupt_state_cannot_override_process_identity(self):
        with tempfile.TemporaryDirectory() as d:
            c = Config(state_dir=d)
            state = Path(d)
            for record in ([], {"pid": "self", "start_ticks": "1"}, {"pid": -1, "start_ticks": "1"}):
                (state / "service.json").write_text(json.dumps(record))
                (state / "health.json").write_text('[]')
                self.assertFalse(status(c)["running"])
                self.assertFalse(stop(c)["stop_requested"])

    def test_backend_load_failure_and_timeout_exit_nonzero(self):
        for body, expected in (("raise SystemExit(0)", "backend_failed"),
                               ("import time; time.sleep(60)", "load_timeout")):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                for suffix in ("vllm", "vllm/entrypoints", "vllm/entrypoints/openai"):
                    folder = root / suffix
                    folder.mkdir(exist_ok=True)
                    (folder / "__init__.py").write_text("")
                (root / "vllm/entrypoints/openai/api_server.py").write_text(body)
                c = Config(state_dir=str(root / "state"), load_timeout_seconds=2, shutdown_timeout_seconds=1,
                           backend_restart_limit=0)
                path = root / "config.json"
                c.save(path)
                env = {**os.environ, "BUDIAN_API_KEY": "fixture-key",
                       "PYTHONPATH": str(root) + os.pathsep + str(Path(__file__).resolve().parents[1])}
                result = subprocess.run([sys.executable, "-m", "budian.worker", str(path)],
                                        env=env, capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(status(c)["running"])
                self.assertEqual(status(c)["phase"], expected)

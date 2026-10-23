"""Real process/socket test with a clearly synthetic vLLM stand-in; never GPU validation."""
import json
import os
from pathlib import Path
import signal
import socket
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config, load
from budian.runtime import start, status, stop


FAKE_BACKEND = '''
import argparse, asyncio, os
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn
p=argparse.ArgumentParser()
p.add_argument('--port',type=int)
a,_=p.parse_known_args()
app=FastAPI()
@app.get('/health')
async def health(): return {'synthetic':True}
@app.post('/v1/chat/completions')
async def completion(r:Request):
 if r.headers.get('authorization') != 'Bearer '+os.environ['VLLM_API_KEY']:
  return JSONResponse({},status_code=401)
 b=await r.json()
 if b.get('stream'):
  async def chunks():
   yield 'data: {"choices":[{"delta":{"content":"synthetic"}}]}\\n\\n'
   if b['messages'][0]['content']=='hold': await asyncio.sleep(60)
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
    def test_service_lifecycle_stream_cancel_and_zdr(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for suffix in ("vllm", "vllm/entrypoints", "vllm/entrypoints/openai"):
                folder = root / suffix
                folder.mkdir(exist_ok=True)
                (folder / "__init__.py").write_text("")
            (root / "vllm/entrypoints/openai/api_server.py").write_text(FAKE_BACKEND)
            c = Config(port=free_port(), backend_port=free_port(), state_dir=str(root / "state"),
                       max_num_seqs=1, load_timeout_seconds=15, shutdown_timeout_seconds=3)
            while c.port == c.backend_port:
                c.backend_port = free_port()
            path = root / "config.json"
            c.save(path)
            c = load(path)
            env = {"PYTHONPATH": str(root) + os.pathsep + str(Path(__file__).resolve().parents[1]),
                   "BUDIAN_API_KEY": "process-test-key"}
            pid = None
            try:
                # CPU fixture only: production preflight remains strict and is tested separately.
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
                    body = {"messages": [{"role": "user", "content": "private-process-fixture"}]}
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
            finally:
                if pid and status(c)["running"]:
                    os.killpg(pid, signal.SIGKILL)
                    try:
                        os.waitpid(pid, 0)
                    except ChildProcessError:
                        pass

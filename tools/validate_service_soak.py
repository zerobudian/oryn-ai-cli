"""Real Linux processes and HTTP sockets with an explicit synthetic inference backend."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from test_service import FAKE_BACKEND, free_port
from budian.config import Config
from budian.runtime import process_ticks, status


def source_digest():
    result=hashlib.sha256()
    for path in sorted((ROOT/'budian').rglob('*.py')):
        result.update(str(path.relative_to(ROOT)).encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def children(pid):
    result = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            if int((path / 'stat').read_text().rsplit(')', 1)[1].split()[1]) == pid:
                result.append(int(path.name))
        except (OSError, ValueError, IndexError):
            pass
    return result


def sample(pid):
    path = Path('/proc') / str(pid)
    rss = int((path/'statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    return {'rss_bytes': rss, 'file_descriptors': len(list((path/'fd').iterdir())),
            'children': len(children(pid))}


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


async def run(duration, fault_interval, growth_mib):
    started = time.monotonic()
    source_hash=source_digest()
    counts = {'requests': 0, 'stream_cancellations': 0, 'backend_crashes': 0,
              'supervisor_crashes': 0, 'monitor_crashes': 0, 'supervisor_starts': 0}
    samples, baselines, owned_groups, peaks = [], {}, {}, {}
    with tempfile.TemporaryDirectory(prefix='oryn-service-soak-') as directory:
        root = Path(directory)
        for suffix in ('vllm', 'vllm/entrypoints', 'vllm/entrypoints/openai'):
            folder = root / suffix; folder.mkdir(exist_ok=True); (folder/'__init__.py').write_text('')
        source = FAKE_BACKEND.replace("uvicorn.run(app,", """
@app.post('/reset_prefix_cache')
@app.post('/reset_mm_cache')
@app.post('/reset_encoder_cache')
async def reset(): return {'success':True}
uvicorn.run(app,""")
        source = source.replace("yield 'data: [DONE]", "yield 'data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\\n\\n'\n   yield 'data: [DONE]")
        (root/'vllm/entrypoints/openai/api_server.py').write_text(source)
        ports = set()
        while len(ports) < 3:
            ports.add(free_port())
        api, backend, monitor_port = ports
        config = Config(port=api, backend_port=backend, dashboard_port=monitor_port, state_dir=str(root/'state'),
                        system_prompt_enabled=False, max_model_len=2048, max_output_tokens=16,
                        load_timeout_seconds=15, shutdown_timeout_seconds=2, backend_restart_limit=2)
        path = root/'service.json'; config.save(path)
        env = {**os.environ, 'PYTHONPATH': str(root) + os.pathsep + str(ROOT),
               'BUDIAN_API_KEY': 'synthetic-soak-key', 'ORYN_EXTERNAL_DASHBOARD': '1'}
        def launch(module):
            process = subprocess.Popen([sys.executable,'-m',module,str(path)],env=env,
                                       stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL,start_new_session=True)
            owned_groups[process.pid] = process_ticks(process.pid)
            return process
        worker, monitor = None, None
        async def wait_ready(client):
            deadline = time.monotonic()+20
            while time.monotonic()<deadline:
                if worker.poll() is not None:
                    raise ValueError('synthetic supervisor exited before readiness')
                try:
                    if status(config).get('phase')=='ready' and (await client.get('/health')).status_code==200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(.1)
            raise ValueError('synthetic supervisor readiness timeout')
        async def stop(process):
            if process is None:
                return
            try:
                os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.to_thread(process.wait,timeout=8)
            except subprocess.TimeoutExpired:
                kill_group(process.pid)
                await asyncio.to_thread(process.wait)
        try:
            monitor = launch('budian.dashboard')
            worker = launch('budian.worker');counts['supervisor_starts']+=1
            async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{api}',trust_env=False,timeout=3,
                                         headers={'Authorization':'Bearer synthetic-soak-key'}) as client:
                await wait_ready(client)
                next_fault = time.monotonic()+fault_interval
                fault = 0
                while time.monotonic()-started < duration:
                    requests = [client.post('/v1/chat/completions',json={
                        'messages':[{'role':'user','content':'fixture'}],'max_tokens':8}) for _ in range(4)]
                    responses = await asyncio.gather(*requests)
                    assert all(response.status_code in {200,429} for response in responses)
                    counts['requests']+=len(responses)
                    async with client.stream('POST','/v1/chat/completions',json={
                        'messages':[{'role':'user','content':'hold'}],'stream':True,'max_tokens':8}) as response:
                        assert response.status_code==200
                        async for line in response.aiter_lines():
                            if line.startswith('data:'):
                                break
                    counts['stream_cancellations']+=1
                    deadline=time.monotonic()+5
                    while True:
                        state=(await client.get('/v1/oryn/status')).json()
                        if state['active_sequences']==0 and state['reserved_tokens']==0 and state['pending_cleanups']==0:
                            break
                        assert time.monotonic()<deadline
                        await asyncio.sleep(.05)
                    for role, process in (('supervisor',worker),('monitor',monitor)):
                        values=sample(process.pid)
                        if role not in baselines or baselines[role][0]!=process.pid:
                            baselines[role]=(process.pid,values)
                        baseline=baselines[role][1]
                        assert values['rss_bytes']-baseline['rss_bytes'] <= growth_mib*1024**2
                        assert values['file_descriptors'] <= baseline['file_descriptors']+8
                        assert values['children'] <= 3
                        peak=peaks.setdefault(role,{'rss_bytes':0,'rss_growth_bytes':0,'fd_growth':0,'children':0})
                        peak['rss_bytes']=max(peak['rss_bytes'],values['rss_bytes'])
                        peak['rss_growth_bytes']=max(peak['rss_growth_bytes'],values['rss_bytes']-baseline['rss_bytes'])
                        peak['fd_growth']=max(peak['fd_growth'],values['file_descriptors']-baseline['file_descriptors'])
                        peak['children']=max(peak['children'],values['children'])
                        samples.append({'role':role,'elapsed_seconds':time.monotonic()-started,**values})
                    if len(samples)>200:
                        del samples[:2]
                    if time.monotonic()>=next_fault:
                        ids=children(worker.pid)
                        for pid in ids:
                            owned_groups[pid]=process_ticks(pid)
                        kind=fault%3;fault+=1
                        if kind==0:
                            assert ids
                            kill_group(ids[0]);counts['backend_crashes']+=1
                            await asyncio.sleep(1.2)
                        elif kind==1:
                            kill_group(worker.pid);worker.wait()
                            for pid in ids:
                                kill_group(pid)
                            counts['supervisor_crashes']+=1
                            await asyncio.sleep(2.1)
                            async with httpx.AsyncClient(trust_env=False,timeout=3) as observer:
                                response=await observer.get(f'http://127.0.0.1:{monitor_port}/api/status')
                                assert response.status_code==200
                                assert response.json()['supervisor']['phase']=='exited'
                                assert response.json()['supervisor']['last_ready_time_unix']>0
                            worker=launch('budian.worker');counts['supervisor_starts']+=1
                        else:
                            kill_group(monitor.pid);monitor.wait()
                            counts['monitor_crashes']+=1
                            monitor=launch('budian.dashboard')
                            async with httpx.AsyncClient(trust_env=False,timeout=3) as observer:
                                deadline=time.monotonic()+8
                                while time.monotonic()<deadline:
                                    try:
                                        if (await observer.get(f'http://127.0.0.1:{monitor_port}/api/status')).status_code==200:
                                            break
                                    except httpx.HTTPError:
                                        pass
                                    await asyncio.sleep(.1)
                                else:
                                    raise ValueError('synthetic independent monitor did not restart')
                        await wait_ready(client)
                        owned_groups={pid:ticks for pid,ticks in owned_groups.items()
                                      if ticks is not None and process_ticks(pid)==ticks}
                        next_fault=time.monotonic()+fault_interval
                    await asyncio.sleep(.2)
                assert not (Path(config.state_dir)/'requests.jsonl').exists()
        finally:
            if worker is not None and worker.poll() is None:
                for pid in children(worker.pid):
                    owned_groups[pid]=process_ticks(pid)
            await stop(worker)
            await stop(monitor)
            for pid,ticks in owned_groups.items():
                if ticks is not None and process_ticks(pid)==ticks:
                    kill_group(pid)
        survivors=sum(process_ticks(pid)==ticks for pid,ticks in owned_groups.items() if ticks is not None)
        assert survivors==0
    assert source_digest()==source_hash, 'Python sources changed during soak'
    return {'status':'passed','actual_seconds':time.monotonic()-started,'requested_seconds':duration,
            'counts':counts,'samples':samples,'resource_peaks':peaks,'growth_budget_mib':growth_mib,'owned_processes_after_cleanup':survivors,
            'python_source_sha256':source_hash,
            'scope':'Linux CPU subprocess/socket fault soak with synthetic inference. Harness emulates service-manager group cleanup and restart. No systemd reboot, GPU, model quality or throughput validation.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration-seconds',type=float,default=600)
    parser.add_argument('--fault-interval-seconds',type=float,default=20)
    parser.add_argument('--max-growth-mib',type=float,default=32)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if not 10<=args.duration_seconds<=86400 or not 2<=args.fault_interval_seconds<=3600 or not 0<args.max_growth_mib<=4096:
        parser.error('duration, fault interval or memory budget outside supported bounds')
    try:
        result=asyncio.run(run(args.duration_seconds,args.fault_interval_seconds,args.max_growth_mib))
    except Exception as exc:
        traceback.print_exc()
        result={'status':'failed','error_type':type(exc).__name__}
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if result['status']!='passed':
        raise SystemExit(1)


if __name__=='__main__':
    main()

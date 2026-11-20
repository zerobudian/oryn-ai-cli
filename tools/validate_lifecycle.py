"""Bounded ASGI fault soak; synthetic backend, no GPU/model/throughput certification."""
import argparse
import asyncio
import gc
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import tracemalloc
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.config import Config
from budian.gateway import create_app


def host_sample():
    rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    descriptors = len(list(Path('/proc/self/fd').iterdir()))
    return {'rss_bytes': rss, 'file_descriptors': descriptors}


async def run(cycles, duration_seconds=None, max_growth_mib=32):
    mode = 'ok'
    entered, unblock = asyncio.Event(), asyncio.Event()
    observed = {'success': 0, 'http_error': 0, 'stream_error': 0, 'cancelled': 0, 'queue_cancelled': 0, 'timeout': 0}
    fixture = {'id':'chatcmpl_fixture','object':'chat.completion','created':0,'model':'budian',
               'choices':[{'index':0,'message':{'role':'assistant','content':'ok'},'finish_reason':'stop'}]}
    async def backend(request):
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'count': 5, 'max_model_len':256})
        if request.url.path.startswith('/reset_'):
            return httpx.Response(200, json={'success':True})
        if mode in {'block', 'timeout'}:
            entered.set()
            await unblock.wait()
        if mode == 'fail':
            return httpx.Response(503)
        if mode == 'malformed':
            return httpx.Response(200, content=b'not JSON')
        body = json.loads(request.content)
        if body.get('stream'):
            value = {'choices':[{'index':0,'delta':{'content':'ok'},'finish_reason':None if mode=='broken' else 'stop'}]}
            return httpx.Response(200, content=b'data: '+json.dumps(value).encode()+b'\n\ndata: [DONE]\n\n',
                                  headers={'Content-Type':'text/event-stream'})
        return httpx.Response(200, json=fixture)
    start = time.perf_counter()
    tracemalloc.start()
    try:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, BUDIAN_API_KEY='fixture-key'):
            app = create_app(Config(max_num_seqs=1, max_model_len=256, max_output_tokens=16,
                                    request_timeout_seconds=1, admission_queue_timeout_seconds=.5, state_dir=directory),
                             'private', httpx.MockTransport(backend))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://fixture',
                                         headers={'Authorization':'Bearer fixture-key'}) as client:
                async def request(stream=False):
                    return await client.post('/v1/chat/completions', json={'messages':[{'role':'user','content':'fixture'}], 'stream':stream})
                await request()
                gc.collect()
                before = tracemalloc.get_traced_memory()[0]
                tasks_before = len(asyncio.all_tasks())
                host_before = host_sample()
                samples = []
                cycle = 0
                while cycle < cycles or duration_seconds is not None and time.perf_counter() - start < duration_seconds:
                    for mode, stream, status in (('ok',False,200),('ok',True,200),('fail',False,503),('malformed',False,502),('broken',True,200)):
                        response = await request(stream)
                        assert response.status_code == status
                        if mode == 'broken':
                            assert b'"error"' in response.content
                            observed['stream_error'] += 1
                        else:
                            observed['success' if status==200 else 'http_error'] += 1
                    mode = 'block'
                    entered.clear()
                    unblock.clear()
                    active = asyncio.create_task(request())
                    await asyncio.wait_for(entered.wait(), 1)
                    queued = asyncio.create_task(request())
                    async with asyncio.timeout(1):
                        while not app.state.admission.waiting:
                            await asyncio.sleep(0)
                    queued.cancel()
                    try:
                        await queued
                    except asyncio.CancelledError:
                        observed['queue_cancelled'] += 1
                    unblock.set()
                    assert (await active).status_code == 200
                    observed['success'] += 1
                    unblock.clear()
                    entered.clear()
                    active = asyncio.create_task(request())
                    await asyncio.wait_for(entered.wait(), 1)
                    active.cancel()
                    try:
                        await active
                    except asyncio.CancelledError:
                        observed['cancelled'] += 1
                    if cycle % 10 == 0:
                        mode = 'timeout'
                        response = await request()
                        assert response.status_code == 504
                        observed['timeout'] += 1
                    mode = 'ok'
                    response = await client.post('/v1/responses', json={'input':'fixture','parallel_tool_calls':False})
                    assert response.status_code == 200 and response.json()['parallel_tool_calls'] is False
                    observed['success'] += 1
                    await asyncio.sleep(0)
                    assert app.state.admission.reserved_tokens == 0 and app.state.admission.waiting == []
                    cycle += 1
                    if cycle % 50 == 0:
                        gc.collect()
                        sample = host_sample()
                        sample.update(cycle=cycle, elapsed_seconds=time.perf_counter()-start)
                        if len(samples) == 200:
                            samples.pop(0)
                        samples.append(sample)
                        assert sample['file_descriptors'] <= host_before['file_descriptors'] + 2
                        assert sample['rss_bytes'] - host_before['rss_bytes'] <= max_growth_mib * 1024**2
                gc.collect()
                after, peak = tracemalloc.get_traced_memory()
                tasks_after = len(asyncio.all_tasks())
                host_after = host_sample()
                assert tasks_after == tasks_before, (tasks_before,tasks_after)
                assert host_after['file_descriptors'] <= host_before['file_descriptors'] + 2
                assert host_after['rss_bytes'] - host_before['rss_bytes'] <= max_growth_mib * 1024**2
                assert after - before <= max_growth_mib * 1024**2
                status = (await client.get('/v1/oryn/status')).json()
                assert status['active_sequences'] == status['reserved_tokens'] == status['preparing_requests'] == 0
                assert not list(Path(directory).iterdir())
        return {'cycles':cycle, 'requested_duration_seconds':duration_seconds, 'outcomes':observed, 'cpu_host_wall_seconds':time.perf_counter()-start,
                'host_before':host_before,'host_after':host_after,'resource_samples':samples,
                'max_allowed_growth_mib':max_growth_mib,
                'traced_current_bytes_after_warmup':before, 'traced_current_bytes_after':after, 'traced_peak_bytes':peak,
                'host_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                'pending_tasks_before':tasks_before,'pending_tasks_after':tasks_after,
                'final_reservations':0,'zdr_files':0,'status':'passed',
                'scope':'Synthetic ASGI faults and Linux process resources; includes deadlines and tracemalloc overhead. No model/GPU execution or throughput certification.'}
    finally:
        tracemalloc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cycles', type=int, default=50)
    parser.add_argument('--duration-seconds', type=float)
    parser.add_argument('--max-growth-mib', type=float, default=32)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not 1 <= args.cycles <= 1000:
        parser.error('cycles must be within 1..1000')
    if args.duration_seconds is not None and not 0 < args.duration_seconds <= 86400:
        parser.error('duration-seconds must be in (0,86400]')
    if not 0 < args.max_growth_mib <= 4096:
        parser.error('max-growth-mib must be in (0,4096]')
    result = asyncio.run(run(args.cycles, args.duration_seconds, args.max_growth_mib))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()

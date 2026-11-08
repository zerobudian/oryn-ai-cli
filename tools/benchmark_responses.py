"""CPU-only complete Responses bridge comparison against an explicit saved baseline."""
import argparse
import asyncio
from functools import partial
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.responses import stream_from_chat


async def run(method, count, width, tool):
    fragment = 'x'*width
    async def chunks():
        for index in range(count):
            delta = {'content':fragment}
            if tool:
                delta = {'tool_calls':[{'index':0,'id':'call_fixture', 'function':{'name':'calc' if index==0 else '', 'arguments':fragment}}]}
            value = {'choices':[{'index':0,'delta':delta,'finish_reason':None}]}
            yield b'data: '+json.dumps(value).encode()+b'\n\n'
        yield b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    final, emitted = None, 0
    async for part in method(chunks(), 'fixture'):
        emitted += len(part)
        if part.startswith(b'event: response.completed\n'):
            final = json.loads(part.split(b'data: ',1)[1])['response']
    assert final is not None
    text = final['output'][0]['arguments'] if tool else final['output'][0]['content'][0]['text']
    assert text == fragment*count
    return emitted, hashlib.sha256(text.encode()).hexdigest()


async def benchmark(baseline, rounds):
    cases = []
    methods = {'baseline':baseline, 'current':stream_from_chat,
               'current_concat':partial(stream_from_chat, buffered=False)}
    for count,width,tool in ((256,32,False),(4096,128,False),(8192,128,False),(4096,128,True)):
        samples = {name:[] for name in methods}
        digests = set()
        for iteration in range(rounds):
            order = tuple(methods) if iteration%2==0 else tuple(reversed(methods))
            for label in order:
                wall,cpu=time.perf_counter(),time.process_time()
                emitted,digest=await run(methods[label],count,width,tool)
                samples[label].append({'wall_seconds':time.perf_counter()-wall,'cpu_seconds':time.process_time()-cpu,'emitted_bytes':emitted})
                digests.add(digest)
        assert len(digests)==1
        memory={}
        for label,method in methods.items():
            tracemalloc.start()
            try:
                await run(method,count,width,tool)
                memory[label]=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        cases.append({'kind':'tool_arguments' if tool else 'text','fragments':count,'fragment_bytes':width,
            'same_final_payload_sha256':next(iter(digests)),'samples':samples,'traced_peak_bytes':memory,
            'median_cpu_seconds':{label:statistics.median(s['cpu_seconds'] for s in values) for label,values in samples.items()}})
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',required=True,help='Trusted saved previous budian/responses.py; Python code will be imported')
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if not 3<=args.rounds<=20:
        parser.error('rounds must be in 3..20')
    path=Path(args.baseline).resolve()
    spec=importlib.util.spec_from_file_location('budian._responses_cpu_baseline',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result={'baseline_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'current_sha256':hashlib.sha256((Path(__file__).resolve().parents[1]/'budian/responses.py').read_bytes()).hexdigest(), 'python':sys.version,
        'rounds':args.rounds,'cases':asyncio.run(benchmark(module.stream_from_chat,args.rounds)),
        'scope':'Actual Python/JSON Responses conversion on synthetic chunks; alternating order and separate tracemalloc. Not GPU, model inference, quality, TTFT or TPOT certification.'}
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'cases':len(result['cases']),'scope':result['scope']}))


if __name__=='__main__':
    main()

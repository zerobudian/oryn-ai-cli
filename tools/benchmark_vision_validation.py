"""Synthetic Base64 validator memory comparison, not an image/inference benchmark."""
from pathlib import Path
import argparse
import base64
import json
import subprocess
import sys
import time
import tracemalloc

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    parser.add_argument('--bytes',type=int,default=8*1024*1024)
    parser.add_argument('--worker',choices=['previous','chunked'])
    args=parser.parse_args()
    if not 1<=args.bytes<=32*1024*1024:parser.error('--bytes must be 1..32MiB')
    if args.worker:
        from budian.vision import validate_inline
        url='data:image/png;base64,'+base64.b64encode(b'x'*args.bytes).decode()
        tracemalloc.start()
        started=time.perf_counter()
        if args.worker=='previous':
            size=len(base64.b64decode(url.split(',',1)[1],validate=True))
        else:
            size=validate_inline(url,args.bytes)
        elapsed=time.perf_counter()-started
        _,peak=tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(json.dumps({'mode':args.worker,'decoded_bytes':size,'elapsed_s':elapsed,'peak_traced_temporary_bytes':peak}))
        return
    if not args.output:parser.error('--output is required')
    results=[]
    for mode in ('previous','chunked'):
        command=[sys.executable,str(Path(__file__).resolve()),'--worker',mode,'--bytes',str(args.bytes)]
        result=subprocess.run(command,check=True,capture_output=True,text=True,timeout=60)
        results.append(json.loads(result.stdout))
    assert all(r['decoded_bytes']==args.bytes for r in results)
    report={'results':results,'decoded_lengths_match':True,
            'scope':'separate CPU processes, one synthetic Base64 payload with input string allocated before tracemalloc; validator temporaries only, no actual image decode/model/GPU or throughput measurement'}
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

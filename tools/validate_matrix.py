"""Serial four-group CUDA smoke coordination; never a quality/performance verdict."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.config import load
from budian.hardware import detect
from budian.model import native_loading

GROUPS = (('int4','bfloat16'), ('int4','fp8'), ('mxfp4','bfloat16'), ('mxfp4','fp8'))


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024*1024):h.update(chunk)
    return h.hexdigest()


def inspect_manifest(path):
    path=Path(path).resolve()
    if path.stat().st_size>1024*1024:
        raise ValueError('matrix manifest too large')
    value=json.loads(path.read_text())
    rows=value.get('groups') if isinstance(value,dict) else None
    if not isinstance(rows,list) or len(rows)!=4:
        raise ValueError('exactly four declared INT4/MXFP4 x BF16/FP8 KV groups required')
    groups={}
    for row in rows:
        if not isinstance(row,dict) or not isinstance(row.get('weights'),str) or not isinstance(row.get('kv'),str):
            raise ValueError('matrix group labels must be strings')
        key=(row['weights'],row['kv'])
        if key not in GROUPS or key in groups:
            raise ValueError('duplicate/unsupported precision group; NVFP4 is excluded')
        groups[key]=row
    result=[]
    for weights,kv in GROUPS:
        row=groups[(weights,kv)]
        entry={'weights_declared':weights,'kv':kv,'status':'pending','blockers':[]}
        for field in ('config','cases'):
            name=row.get(field)
            if not isinstance(name,str) or not name:
                entry['blockers'].append('missing_'+field)
                continue
            target=(path.parent/name).resolve()
            limit=1024*1024 if field=='config' else 64*1024*1024
            if not target.is_file() or not 0<target.stat().st_size<=limit:
                entry['blockers'].append('missing_or_unbounded_'+field)
                continue
            entry[field]=str(target)
            entry[field+'_sha256']=digest(target)
        if 'config' in entry:
            config=load(entry['config'])
            if config.kv_cache_dtype!=kv:
                entry['blockers'].append('config_kv_does_not_match_declared_group')
            if config.inference_backend=='mlx':
                entry['blockers'].append('cuda_matrix_requires_vllm')
            model=Path(config.repository.path)
            if not config.repository.path or not model.is_dir():
                entry['blockers'].append('local_model_directory_required')
            elif native_loading(str(model)):
                entry['blockers'].append('nvfp4_outside_acceptance_scope')
        if entry['blockers']:
            entry['status']='blocked'
        result.append(entry)
    return result


def terminate_group(process, grace=5):
    """Only the session created by this coordinator; confirm it is gone."""
    for sig,seconds in ((signal.SIGTERM,grace),(signal.SIGKILL,2)):
        try:
            os.killpg(process.pid,sig)
        except ProcessLookupError:
            process.wait(timeout=2)
            return True
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            process.poll()
            try:
                os.killpg(process.pid,0)
            except ProcessLookupError:
                process.wait(timeout=2)
                return True
            time.sleep(.05)
    return False


def run_child(argv,timeout):
    # Raw diagnostics remain in the operator's terminal, never a hidden content log.
    process=subprocess.Popen(argv,start_new_session=True)
    timed_out=False
    try:
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True
    finally:
        cleaned=terminate_group(process)
    return {'returncode':process.returncode,'timed_out':timed_out,'process_group_cleanup_confirmed':cleaned}


def run(manifest,output_dir,execute=False,timeout=3600,output_tokens=16,weights=None):
    if type(execute) is not bool or type(output_tokens) is not int or not 1<=output_tokens<=131072:
        raise ValueError('execute must be boolean and output_tokens must be in 1..131072')
    try:
        bounded=type(timeout) in (int,float) and math.isfinite(timeout) and 0<timeout<=86400
    except OverflowError:
        bounded=False
    if not bounded:
        raise ValueError('per-group timeout must be finite within 0..86400 seconds')
    if weights not in (None, 'int4', 'mxfp4'):
        raise ValueError('weights filter must be int4, mxfp4 or omitted')
    groups=inspect_manifest(manifest)
    if weights is not None:
        groups=[group for group in groups if group['weights_declared']==weights]
    output=Path(output_dir).resolve()
    output.mkdir(parents=True,exist_ok=False)
    report={'schema':1,'mode':'execute' if execute else 'plan','status':'planned','groups':groups,
        'acceptance':'not_completed','weight_precision_verification':'declared_labels_only; inspect actual loaded methods per worker',
        'quality_verified':False,'throughput_verified':False,'context_128k_quality_verified':False,
        'weight_filter':weights,
        'scope':'Independent serial text CUDA forward smokes for selected groups. Not the full visual/needle/quality/concurrency/MTP-speed acceptance suite. No NVFP4 test or model/config substitution.'}
    target=output/'matrix.json'
    def save():target.write_text(json.dumps(report,indent=2)+'\n')
    save()
    if any(g['blockers'] for g in groups):
        report['status']='blocked';save();return report
    if not execute:
        return report
    hardware=detect()
    report['hardware']=hardware
    if not hardware['gpus'] or not hardware['packages'].get('vllm') or not (hardware.get('cuda_runtime') or {}).get('available'):
        report['status']='blocked';report['reason']='matching_gpu_cuda_and_vllm_required';save();return report
    failed=False
    for index,group in enumerate(groups):
        if failed:
            group['status']='not_run_after_failure';continue
        try:
            if any(digest(Path(group[k]))!=group[k+'_sha256'] for k in ('config','cases')):
                raise ValueError('acceptance inputs changed since preflight')
            result_path=output/f'group-{index+1}.json'
            group['status']='running';save()
            outcome=run_child([sys.executable,str(Path(__file__).with_name('validate_gpu.py')),
                '--config',group['config'],'--cases',group['cases'],'--output',str(result_path),
                '--output-tokens',str(output_tokens)],timeout)
            group.update(outcome)
            if outcome['timed_out'] or not outcome['process_group_cleanup_confirmed'] or outcome['returncode']!=0:
                group['status']='failed';failed=True
            else:
                if not result_path.is_file() or result_path.stat().st_size>32*1024*1024:
                    raise ValueError('missing/unbounded forward report')
                child=json.loads(result_path.read_text())
                if child.get('status')!='smoke_completed' or child.get('real_forward') is not True or not child.get('model_fingerprint'):
                    raise ValueError('child did not report a real model forward')
                group.update(status='smoke_completed',report=str(result_path),report_sha256=digest(result_path),
                             model_fingerprint=child['model_fingerprint'])
        except KeyboardInterrupt:
            group['status']='cancelled'
            for remaining in groups[index+1:]:remaining['status']='not_run_after_cancel'
            report['status']='cancelled';save();raise
        except (OSError,ValueError,TypeError,subprocess.SubprocessError) as exc:
            group.update(status='failed',error_type=type(exc).__name__);failed=True
        save()
    report['status']='failed' if failed else 'smoke_completed'
    save();return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output-dir',required=True,help='New directory; existing results are never overwritten')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--per-group-timeout',type=float,default=3600)
    parser.add_argument('--output-tokens',type=int,default=16)
    parser.add_argument('--weights',choices=('int4','mxfp4'),help='Run only the two KV variants for this weight format on this device')
    args=parser.parse_args()
    try:
        result=run(args.manifest,args.output_dir,args.execute,args.per_group_timeout,args.output_tokens,args.weights)
    except (OSError,ValueError,TypeError,subprocess.SubprocessError) as exc:
        parser.exit(2,'matrix rejected: '+type(exc).__name__+'\n')
    print(json.dumps(result,indent=2))
    if result['status'] not in ('planned','smoke_completed'):
        raise SystemExit(2)


if __name__=='__main__':
    main()

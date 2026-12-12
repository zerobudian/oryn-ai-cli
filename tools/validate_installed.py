"""Check installed distribution, CLI behavior, code bytes and license preservation."""


def artifact_paths(project, version, explicit=None):
    from pathlib import Path
    directory = Path(explicit).resolve() if explicit else project/'dist'
    if not explicit and not directory.exists():
        directory = project/'delivery'/version
    names = (f'oryn_ai_cli-{version}-py3-none-any.whl', f'oryn_ai_cli-{version}.tar.gz')
    if not all((directory/name).is_file() for name in names):
        raise ValueError('both current-version wheel and sdist required in --artifact-dir (or dist/, delivery/<version>/)')
    return tuple(directory/name for name in names)


def main():
    import asyncio
    import hashlib
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tarfile
    import tempfile
    import zipfile

    import httpx

    import argparse
    import tomllib
    parser = argparse.ArgumentParser(description='Validate installed Linux wheel outside its checkout; no GPU required')
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--artifact-dir', help='Directory containing both wheel and sdist; defaults to dist/ or delivery/<version>/')
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    version = tomllib.loads((project / 'pyproject.toml').read_text())['project']['version']
    try:
        wheel, sdist = artifact_paths(project, version, args.artifact_dir)
    except ValueError as exc:
        parser.error(str(exc))
    checks = []


    def check(name, value):
        if not value:
            raise AssertionError(name)
        checks.append(name)


    def cli(*args):
        return subprocess.run([sys.executable, '-m', 'budian.cli', *args],
                              capture_output=True, text=True, timeout=30)


    async def cache_auth():
        from fastapi import FastAPI
        from budian.backend_cache import BackendCacheMiddleware
        app = FastAPI()
        app.add_middleware(BackendCacheMiddleware)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://local') as client:
            return (await client.post('/reset_prefix_cache')).status_code == 401


    import budian
    check('installed version', importlib.metadata.version('oryn-ai-cli') == budian.__version__ == version)
    check('imports isolated installed package', not Path(budian.__file__).is_relative_to(project))
    from budian import mlx_backend
    check('MLX adapter imports without eager Metal loading',
          Path(mlx_backend.__file__).is_relative_to(Path(budian.__file__).parent) and 'mlx' not in sys.modules and 'mlx.core' not in sys.modules)
    from budian import mlx_vision
    check('MLX vision adapter imports without optional runtime', Path(mlx_vision.__file__).is_relative_to(Path(budian.__file__).parent) and 'mlx_vlm' not in sys.modules)
    from budian.upstream_patches import manifest
    check('installed upstream patch manifest matches source', manifest() == json.loads((project/'budian/patches/mtp-sm120.json').read_text()))
    check('installed CPU cost patch manifest matches source', manifest('av-cpu-costs') == json.loads((project/'budian/patches/av-cpu-costs.json').read_text()))
    check('installed experimental AWQ patch manifest matches source', manifest('awq-sm89-chunked') == json.loads((project/'budian/patches/awq-sm89-chunked.json').read_text()))
    check('installed experimental AWQ MoE patch manifest matches source', manifest('awq-moe-channel') == json.loads((project/'budian/patches/awq-moe-channel.json').read_text()))
    from budian import av_cpu
    check('CPU optimization imports without NumPy or CUDA initialization', av_cpu.np is None)
    from budian.response_client import final_response, final_response_async
    check('stream collectors import without optional OpenAI SDK', callable(final_response) and callable(final_response_async) and 'openai' not in sys.modules)
    installed = Path(budian.__file__).parent
    sources = list((project/'budian').glob('*.py'))
    check('all installed Python modules match checkout', all((installed/p.name).read_bytes() == p.read_bytes() for p in sources))
    plugins = [p for p in importlib.metadata.entry_points(group='vllm.general_plugins') if p.name == 'budian_mx']
    check('one importable plugin entry point', len(plugins) == 1 and plugins[0].value == 'budian.vllm_plugin:register')
    check('legacy and Oryn entry points retained', all(importlib.metadata.entry_points(group='console_scripts',name=n)
          for n in ('oryn','oryn-bench','oryn-eval','budian','budian-bench','budian-eval')))
    check('new installed cache bridge denies missing backend key', asyncio.run(cache_auth()))
    from budian.config import CONTEXT_LIMIT, NATIVE_CONTEXT_CEILING, Config
    check('installed context limits provide 384K default and explicit 1M',
          CONTEXT_LIMIT == 384 * 1024 and NATIVE_CONTEXT_CEILING == 1_048_576)
    Config(max_model_len=NATIVE_CONTEXT_CEILING).validate()
    try:
        Config(temperature=10**400).validate()
    except ValueError:
        check('installed numeric validation rejects huge integer', True)
    else:
        raise AssertionError('numeric validation')
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        check('CLI help outside checkout', cli('--help').returncode == 0)
        check('blank model init', cli('init').returncode == 0)
        config_path = Path('budian.json')
        initial = config_path.read_bytes()
        config = json.loads(initial)
        check('no guessed model sources', all(config['repository'][k] == '' for k in ('repo_id','revision','path','modelscope_repo_id','modelscope_revision')))
        check('ZDR default and CPU offload disabled', config['retention'] == 'zdr' and config['cpu_kv_cache_gib'] == 0)
        result = cli('config','set','temperature',str(10**400))
        check('CLI huge integer is structured error without traceback', result.returncode == 2 and 'error' in json.loads(result.stderr) and 'Traceback' not in result.stderr)
        check('invalid setting preserves config bytes', config_path.read_bytes() == initial)
        result = cli('download')
        check('blank source download fails without substitution', result.returncode == 2 and 'empty' in json.loads(result.stderr)['error'])
        check('native MTP default configured only when enabled', json.loads(cli('mtp-plan').stdout)['mode'] == 'disabled')
        check('CPU KV planning default disabled', json.loads(cli('host-kv-plan').stdout)['enabled'] is False)
        check('installed backend plan retains platform default', json.loads(cli('backend-plan').stdout)['backend'] in {'vllm','mlx'})
        admission = json.loads(cli('admission-plan').stdout)['settings']
        check('installed adaptive policy defaults to the 384K context target',
              admission['adaptive_admission'] is True and admission['max_model_len'] == 384 * 1024
              and config['auto_fit_context'] is True)
        check('stop idle service is harmless', cli('stop').returncode == 0)
    os.chdir(project.parent)
    with zipfile.ZipFile(wheel) as archive:
        check('wheel contains exact current code', all(archive.read('budian/'+p.name) == p.read_bytes() for p in sources))
        check('removed OpenJEV adapter absent from wheel', 'budian/openjev06.py' not in archive.namelist())
        check('wheel original Apache license preserved', any(n.endswith('/licenses/LICENSE') and archive.read(n) == (project/'LICENSE').read_bytes() for n in archive.namelist()))
        check('wheel upstream local decision license preserved', archive.read('budian/licenses/OpenJev-Apache-2.0.txt') == (project/'budian/licenses/OpenJev-Apache-2.0.txt').read_bytes())
        check('wheel MLX-LM MIT license preserved', archive.read('budian/licenses/MLX-LM-MIT.txt') == (project/'budian/licenses/MLX-LM-MIT.txt').read_bytes())
        check('wheel MLX-VLM MIT license preserved', archive.read('budian/licenses/MLX-VLM-MIT.txt') == (project/'budian/licenses/MLX-VLM-MIT.txt').read_bytes())
        check('wheel CPU patch recipe matches source', archive.read('budian/patches/av-cpu-costs.json') == (project/'budian/patches/av-cpu-costs.json').read_bytes())
        check('wheel AWQ patch recipe matches source', archive.read('budian/patches/awq-sm89-chunked.json') == (project/'budian/patches/awq-sm89-chunked.json').read_bytes())
        check('wheel AWQ MoE patch recipe matches source', archive.read('budian/patches/awq-moe-channel.json') == (project/'budian/patches/awq-moe-channel.json').read_bytes())
    with tarfile.open(sdist) as archive:
        check('sdist contains exact current code', all(archive.extractfile(f'oryn_ai_cli-{version}/budian/'+p.name).read() == p.read_bytes() for p in sources))
        check('removed OpenJEV adapter absent from sdist', f'oryn_ai_cli-{version}/budian/openjev06.py' not in archive.getnames())
        check('sdist includes exact current delivery and validation tools', all(archive.extractfile(f'oryn_ai_cli-{version}/tools/'+p.name).read() == p.read_bytes() for p in (project/'tools').glob('*.py')))
    result = subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True,timeout=30)
    check('installed dependency metadata consistent', result.returncode == 0)
    report = {'version':version,'checks':checks,'passed':len(checks),'code_modules_compared':len(sources),
              'artifacts':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (wheel,sdist)},
              'scope':'isolated installation with existing CPU dependencies; no vLLM/CUDA import or model execution'}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'checks_passed':len(checks),'modules_compared':len(sources)}))


if __name__ == '__main__':
    main()

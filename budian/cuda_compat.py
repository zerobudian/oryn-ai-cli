"""Version policy for the maintained SM120 deployment, not kernel certification."""
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess

from .optimization import selected_devices


def version(value, ceiling=False):
    if not isinstance(value, str):
        raise ValueError("CUDA version must be a string")
    if ceiling and re.fullmatch(r"\d{1,3}\.x", value):
        return int(value.split('.')[0]), 999
    match = re.fullmatch(r"(\d{1,3})\.(\d{1,3})(?:\.\d{1,4})?", value)
    if not match:
        raise ValueError("CUDA version must be major.minor; an explicit ceiling may use major.x")
    return int(match[1]), int(match[2])


def plan(config, hardware):
    devices = selected_devices(hardware)[:config.tensor_parallel_size]
    applicable = any(str(g.get('compute_capability')) == '12.0' for g in devices)
    runtime = hardware.get('cuda_runtime') or {}
    observed = runtime.get('build_cuda')
    problems = []
    preferred = '12.9'
    if applicable:
        try:
            actual, maximum = version(observed), version(config.cuda_runtime_ceiling, ceiling=True)
            preferred = '12.9' if maximum >= (12, 9) else ('12.8' if maximum >= (12, 8) else None)
            if actual < (12, 8):
                problems.append('SM120 native deployment requires a CUDA runtime >=12.8')
            if actual > maximum:
                problems.append(f'PyTorch CUDA runtime {observed} exceeds configured ceiling {config.cuda_runtime_ceiling}')
        except ValueError:
            problems.append('cannot establish the PyTorch CUDA runtime version for the SM120 deployment')
    return {'applicable': applicable, 'status': 'blocked' if problems else (
                'compatible_version_only' if applicable else 'not_applicable'),
            'observed_runtime': observed, 'minimum_runtime': '12.8',
            'maximum_runtime': config.cuda_runtime_ceiling, 'preferred_runtime': preferred,
            'installed_packages': hardware.get('packages', {}), 'problems': problems,
            'note': 'uses torch.version.cuda, not nvidia-smi driver compatibility; version compatibility does not verify SM120 binaries, optional kernels or model execution; no automatic dependency upgrades'}


def nvcc_path(environment=None):
    """Locate the toolkit compiler that FlashInfer would actually use."""
    env = os.environ if environment is None else environment
    for root in (env.get('CUDA_HOME'), env.get('CUDA_PATH')):
        if root:
            candidate = os.path.join(root, 'bin', 'nvcc')
            if os.path.isfile(candidate):
                return candidate
    return shutil.which('nvcc', path=env.get('PATH'))


def nvcc_release(text):
    match = re.search(r'release\s+(\d{1,3})\.(\d{1,3})', text or '')
    return f'{match[1]}.{match[2]}' if match else None


def toolkit(environment=None, run=subprocess.run):
    path = nvcc_path(environment)
    if path is None:
        return {'nvcc': None, 'release': None}
    try:
        result = run([path, '--version'], capture_output=True, text=True, timeout=10)
        return {'nvcc': path, 'release': nvcc_release(result.stdout)}
    except (OSError, subprocess.SubprocessError):
        return {'nvcc': path, 'release': None}


def _cubin_installed():
    try:
        importlib.metadata.version('flashinfer-cubin')
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def _flashinfer_installed():
    return importlib.util.find_spec('flashinfer') is not None


def native_fp4_readiness(native, hardware, kit, attention_backend=None, environment=None, cubin=None, flashinfer=None):
    """Detect the SM120 NVFP4 JIT trap before the backend spends minutes loading.

    A present toolkit older than 12.9 makes vLLM/FlashInfer try to build
    sm_120f FP4 kernels and fail during engine init. A missing nvcc instead
    makes vLLM fall back to prebuilt kernels, so it is not a problem.
    """
    env = os.environ if environment is None else environment
    applicable = (bool(native) and native.get('format') == 'NVFP4' and
                  any(str(g.get('compute_capability')) == '12.0' for g in hardware.get('gpus', [])))
    installed = flashinfer if flashinfer is not None else _flashinfer_installed()
    result = {'applicable': applicable, 'toolkit': kit,
              'prebuilt_cubin': cubin if cubin is not None else _cubin_installed(),
              'flashinfer': installed, 'mitigated': None, 'problems': []}
    if not applicable or not installed:
        result['mitigated'] = True if applicable else None
        if applicable:
            result['note'] = 'flashinfer not installed; vLLM uses prebuilt kernels'
        return result
    release = (kit or {}).get('release')
    if release is None:
        result['mitigated'] = True
        result['note'] = 'nvcc unavailable; vLLM falls back to prebuilt kernels'
        return result
    try:
        older = version(release) < (12, 9)
    except ValueError:
        older = True
    if not older:
        result['mitigated'] = True
        return result
    if result['prebuilt_cubin']:
        result['mitigated'] = True
        result['note'] = 'flashinfer-cubin provides prebuilt SM120 kernels'
        return result
    disabled = env.get('VLLM_DISABLED_KERNELS', '')
    kernels_disabled = any(name.startswith('FlashInfer') and 'NvFp4' in name
                           for name in disabled.split(','))
    attention = attention_backend or env.get('VLLM_ATTENTION_BACKEND')
    result['mitigated'] = bool(kernels_disabled and attention in {'TRITON_ATTN', 'FLASH_ATTN'})
    if not result['mitigated']:
        result['problems'].append(
            f'SM120 NVFP4 with CUDA toolkit {release}: FlashInfer cannot build sm_120f FP4 kernels '
            'and engine init fails after loading weights; install flashinfer-cubin or a CUDA toolkit >=12.9, '
            'or disable FlashInfer NVFP4 kernels (VLLM_DISABLED_KERNELS=...NvFp4...) and set attention_backend=TRITON_ATTN')
    return result


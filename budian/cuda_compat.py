"""Version policy for the maintained SM120 deployment, not kernel certification."""
import re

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

"""Apple Silicon preflight; unified memory is not a second KV storage tier."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .config import finite_number
from .model import inspect_model, json_object


def detect(model_path='', vision=False):
    packages = {}
    for name in ('mlx', 'mlx-lm', 'psutil', *(('mlx-vlm', 'Pillow') if vision else ())):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {'system': platform.system(), 'machine': platform.machine(),
              'macos': platform.mac_ver()[0], 'packages': packages, 'metal': None}
    if result['system'] != 'Darwin' or result['machine'] != 'arm64':
        return result
    if packages['mlx'] and packages['mlx-lm']:
        command = [sys.executable, '-m', 'budian.mlx_backend', '--probe']
        if model_path:
            command += ['--model', model_path]
        if vision:
            command += ['--vision']
        try:
            probe = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30,
                                   env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
            result['metal'] = json.loads(probe.stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            result['metal'] = {'available': False, 'probe_failed': True}
    return result


def memory_plan(config, device):
    total = device.get('memory_size')
    recommended = device.get('max_recommended_working_set_size')
    available = device.get('memory_available')
    if not all(type(v) is int and v > 0 for v in (total, recommended, available)) or available > total:
        raise ValueError('Metal did not establish the unified-memory capacity')
    from .modes import host_reserve
    reserve = host_reserve(config) * 2**30
    if not finite_number(reserve) or reserve >= total:
        raise ValueError('unified-memory reserve leaves no inference budget')
    safe = min(recommended, int(total - reserve), int(available - reserve))
    requested = config.mlx_memory_limit_gib
    if requested is not None:
        requested_bytes = requested * 2**30
        if not finite_number(requested_bytes) or requested_bytes > safe:
            raise ValueError('requested MLX memory limit exceeds recommended capacity or OS reserve')
        safe = int(requested_bytes)
    cache = config.mlx_cache_limit_mib * 2**20
    if safe <= 0 or cache >= safe:
        raise ValueError('MLX allocator cache must fit inside the inference memory budget')
    return {'memory_limit_bytes': safe, 'allocator_cache_limit_bytes': cache,
            'system_reserve_bytes': int(reserve), 'memory_size': total,
            'max_recommended_working_set_size': recommended, 'memory_available_at_probe': available,
            'note': 'MLX allocation guideline, not a physical-memory or OOM guarantee; no sysctl changes and no separate GPU-to-RAM KV tier'}


def constraints(config):
    problems = []
    if config.tensor_parallel_size != 1 or config.max_num_seqs != 1:
        problems.append('MLX first release requires tensor_parallel_size=1 and max_num_seqs=1')
    if config.retention != 'zdr' or config.cpu_kv_cache_gib != 0:
        problems.append('MLX first release requires ZDR and disables retained/CPU-offloaded KV')
    if config.mtp_enabled:
        problems.append('native MTP is unavailable on the MLX backend')
    if config.kv_cache_dtype != 'auto':
        problems.append('MLX uses its checkpoint-native KV dtype; CUDA BF16/FP8 KV overrides are unavailable')
    if config.activation_dtype != 'auto':
        problems.append('MLX preserves checkpoint dtypes; explicit activation dtype overrides are unavailable')
    if config.safety_backend != 'disabled' and config.safety_device != 'cpu':
        problems.append('MLX local safety requires safety_device=cpu')
    if config.enable_auto_tool_choice or config.tool_call_parser not in (None, 'auto') or config.reasoning_parser not in (None, 'auto'):
        problems.append('MLX first release requires disabled auto tool choice and no explicit CUDA parser overrides')
    if (config.performance_profile != 'auto' or config.chunked_prefill is not None or
            config.enforce_eager is not None or config.max_num_batched_tokens is not None or
            config.attention_backend is not None or config.moe_backend != 'auto' or
            config.cudagraph_capture_sizes is not None):
        problems.append('CUDA performance/backend overrides cannot be applied to MLX')
    return problems


def checkpoint_problems(config, report):
    source = json_object((Path(config.repository.path) / 'config.json').read_text())
    problems = []
    if config.vision_enabled:
        if source.get('model_file'):
            problems.append('MLX-VLM checkpoint-defined Python model_file is disabled, including local custom code')
        if not isinstance(source.get('vision_config'), dict) or not source['vision_config']:
            problems.append('MLX-VLM requires an actual declared vision_config')
    quant = source.get('quantization')
    other = report.get('quantization_config')
    if (other and other != quant) or (Path(config.repository.path) / 'hf_quant_config.json').exists():
        problems.append('provide a separately exported MLX checkpoint; CUDA quantized exports are not reinterpreted')
    if quant is not None:
        if (not isinstance(quant, dict) or quant.get('bits') not in (4, 8) or
                quant.get('group_size') not in (32, 64, 128) or quant.get('mode', 'affine') != 'affine'):
            problems.append('MLX first release supports native affine 4/8-bit exports only')
        else:
            for key, entry in quant.items():
                if key in {'bits', 'group_size', 'mode'}:
                    continue
                if entry is not False and (not isinstance(entry, dict) or entry.get('bits') not in (4, 8) or
                                           entry.get('group_size') not in (32, 64, 128) or entry.get('mode', 'affine') != 'affine'):
                    problems.append('unsupported MLX per-layer quantization entry')
                    break
    elif any(t['dtype'] not in {'BF16', 'F16', 'F32'} for t in report['tensors'].values()):
        problems.append('packed/low-precision tensors require a supported native MLX quantization map')
    if report['adapter_config'] is not None or report['unmerged_adapter_tensors']:
        problems.append('provide a merged MLX checkpoint; unmerged adapters are not loaded implicitly')
    limit = report['text_config'].get('max_position_embeddings')
    if type(limit) is not int or limit < config.max_model_len:
        problems.append('model configuration does not establish the requested context length')
    return problems


def preflight(config, report=None, hardware=None):
    report = inspect_model(config.repository.path, full_hash=True) if report is None else report
    hardware = detect(config.repository.path, config.vision_enabled) if hardware is None else hardware
    problems = constraints(config) + checkpoint_problems(config, report)
    if hardware['system'] != 'Darwin' or hardware['machine'] != 'arm64':
        problems.append('MLX Metal serving requires native macOS on Apple Silicon; no automatic CPU fallback')
    packages = hardware['packages']
    if any(not packages.get(name) for name in ('mlx', 'mlx-lm', 'psutil')):
        problems.append('install the Apple optional dependencies: pip install oryn-ai-cli[apple]')
    if config.vision_enabled and any(not packages.get(name) for name in ('mlx-vlm', 'Pillow')):
        problems.append('install Apple vision dependencies: pip install oryn-ai-cli[apple-vision]')
    metal = hardware.get('metal') or {}
    if not metal.get('available') or not metal.get('api_supported') or not metal.get('model_supported'):
        problems.append('Metal/API/model-class probe did not establish MLX support')
    if config.vision_enabled and not metal.get('vision_supported'):
        problems.append('MLX-VLM did not establish a built-in vision model and chat-template contract')
    memory = None
    try:
        memory = memory_plan(config, metal.get('device', {}))
        if report['weight_bytes'] + memory['allocator_cache_limit_bytes'] >= memory['memory_limit_bytes']:
            problems.append('on-disk weights plus allocator cache exceed the MLX memory budget before KV/workspace')
    except ValueError as exc:
        problems.append(str(exc))
    warnings = ['Apple backend and actual checkpoint are not hardware-validated in this CPU release',
                'tools, native MTP and retained KV remain unavailable; image support requires actual MLX-VLM export and separate validation']
    if config.verification_mode == 'verified':
        problems.append('MLX verified mode requires a separate Apple hardware acceptance workflow; unavailable in this release')
    if config.safety_backend != 'disabled':
        from .decision_models import local_manifest
        try:
            if local_manifest(config)['sdk_version'] is None:
                problems.append('local decision SDK is not installed')
        except ValueError as exc:
            problems.append(str(exc))
    return {'ready': not problems, 'backend': 'mlx', 'problems': problems, 'warnings': warnings,
            'verification_status': 'unverified', 'hardware': hardware, 'memory_plan': memory,
            'vision_limits': {name: getattr(config, name) for name in ('vision_max_images', 'vision_max_image_bytes',
                              'vision_max_image_pixels', 'vision_max_total_pixels')} if config.vision_enabled else None,
            'model_fingerprint': report['fingerprint'],
            'execution': {'backend': 'mlx', 'options': {}, 'selected_gpus': [], 'problems': problems}}

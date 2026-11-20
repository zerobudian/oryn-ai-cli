"""Choose the inference engine without importing CUDA or Metal packages."""
import platform


def selected(config, system=None, machine=None):
    if config.inference_backend != 'auto':
        return config.inference_backend
    system = platform.system() if system is None else system
    machine = platform.machine() if machine is None else machine
    return 'mlx' if system == 'Darwin' and machine == 'arm64' else 'vllm'


def plan(config):
    backend = selected(config)
    return {'backend': backend, 'requested': config.inference_backend,
            'platform': platform.system(), 'machine': platform.machine(),
            'capabilities': {'text': True, 'streaming': True,
                             'tools': backend == 'vllm', 'vision': backend == 'vllm' or config.vision_enabled,
                             'mtp': backend == 'vllm', 'retained_kv': backend == 'vllm'},
            'status': 'configuration_only', 'hardware_execution_verified': False}


def memory_kv_enabled(config):
    return config.kv_retention_enabled and selected(config) == 'vllm'

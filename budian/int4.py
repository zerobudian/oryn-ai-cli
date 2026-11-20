"""Declared INT4 checkpoint metadata, not a weight conversion or kernel guarantee."""
from pathlib import Path
from .model import json_object


def checkpoint(directory):
    if not directory:
        return None
    path = Path(directory) / 'config.json'
    if not path.is_file():
        return None
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError('model config exceeds INT4 inspection limit')
    config = json_object(path.read_text())
    quant = config.get('quantization_config')
    if quant is None and isinstance(config.get('text_config'), dict):
        quant = config['text_config'].get('quantization_config')
    if not isinstance(quant, dict):
        return None
    method = quant.get('quant_method')
    if not isinstance(method, str) or method.lower() not in {'awq', 'gptq'}:
        return None
    bits = quant.get('bits')
    if type(bits) is not int or bits != 4:
        return None
    return {'format': 'INT4', 'method': method.lower(), 'bits': bits,
            'group_size': quant.get('group_size'),
            'kernel_selection': 'native_vllm_mixed_precision_dispatch',
            'verified': False,
            'note': 'declared format only; vLLM must validate shapes, packing, scale, zero-points and kernel availability before loading'}

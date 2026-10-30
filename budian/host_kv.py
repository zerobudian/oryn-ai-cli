"""Bound native vLLM CPU prefix-KV offload; not a session snapshot allocator."""
from pathlib import Path
import shutil
import subprocess
import csv
import io
from .optimization import selected_devices

GIB = 1 << 30


def memory_snapshot():
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        values[key] = int(value.strip().split()[0]) * 1024
    total, available = values['MemTotal'], values['MemAvailable']
    # cgroup v2: the container limit, not the physical server's RAM, is authoritative.
    limit_path = Path('/sys/fs/cgroup/memory.max')
    if limit_path.exists():
        limit = limit_path.read_text().strip()
        if limit != 'max':
            current = int(Path('/sys/fs/cgroup/memory.current').read_text())
            total = min(total, int(limit))
            available = min(available, max(0, int(limit) - current))
    return {'total_bytes': total, 'available_bytes': available,
            'shm_free_bytes': shutil.disk_usage('/dev/shm').free}


def plan(config, memory=None):
    if config.cpu_kv_cache_gib == 0:
        return {'enabled': False, 'engine_options': {}}
    if config.retention == 'zdr':
        raise ValueError('CPU KV retention is incompatible with ZDR; explicitly select retention=kv')
    memory = memory_snapshot() if memory is None else memory
    cap = max(0, min(memory['total_bytes'] // 2,
                     memory['available_bytes'] - int(config.host_ram_reserve_gib * GIB),
                     int(memory['shm_free_bytes'] * .8)))
    budget = cap if config.cpu_kv_cache_gib is None else int(config.cpu_kv_cache_gib * GIB)
    if budget < GIB or budget > cap:
        raise ValueError('CPU KV pool must fit RAM/cgroup and /dev/shm with reserve, minimum 1 GiB; enlarge shm or reduce the budget')
    return {'enabled': True, 'cpu_bytes': budget,
            'engine_options': {'kv_transfer_config': {'kv_connector': 'OffloadingConnector', 'kv_role': 'kv_both',
                'kv_connector_extra_config': {'cpu_bytes_to_use': budget, 'eviction_policy': 'lru', 'offload_prompt_only': False}}},
            'semantics': 'native block prefix offload/load, immediate stores and LRU; no per-session two-tier TTL'}


def gpu_utilization(config, devices):
    if config.cpu_kv_cache_gib == 0:
        return config.gpu_memory_utilization
    if not devices:
        raise ValueError('GPU capacity required to reserve VRAM for CPU KV mode')
    ratios = [min(.9, (g['total_mib'] - 2048) / g['total_mib'],
                  (g['free_mib'] - 2048) / g['total_mib']) for g in devices]
    result = min(config.gpu_memory_utilization, *ratios)
    if result <= 0:
        raise ValueError('insufficient available VRAM for the 2 GiB startup reserve')
    return result


def runtime_pressure(config):
    """Periodic admission guard, not an atomic guarantee against external allocations."""
    memory = memory_snapshot()
    host = memory['available_bytes'] < config.host_ram_reserve_gib * GIB or memory['available_bytes'] < memory['total_bytes'] * .1
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.free', '--format=csv,noheader,nounits'],
                            check=True, capture_output=True, text=True, timeout=2)
    rows = [dict(index=int(r[0]), uuid=r[1].strip(), total_mib=float(r[2]), free_mib=float(r[3]))
            for r in csv.reader(io.StringIO(result.stdout), skipinitialspace=True)]
    import os
    devices = selected_devices({'gpus': rows, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')})[:config.tensor_parallel_size]
    if not devices:
        raise ValueError('cannot identify GPUs for runtime reserve guard')
    gpu = any(g['free_mib'] < 2048 or g['free_mib'] < g['total_mib'] * .1 for g in devices)
    return host or gpu

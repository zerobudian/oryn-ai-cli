"""Bound native vLLM CPU prefix-KV offload; not a session snapshot allocator."""
from pathlib import Path
import shutil
import subprocess
import csv
import io
import math
from .optimization import selected_devices
from .modes import gpu_target, host_reserve

GIB = 1 << 30


def gib_bytes(value):
    # Multiplying a finite float by GiB can overflow before int() sees it.
    numerator, denominator = value.as_integer_ratio()
    return numerator * GIB // denominator


class CacheCycles:
    """Global generation deadlines, not per-session idle timers.

    Only advance after a successful reset; a failed reset must keep admission
    draining. GPU reset preserves the CPU generation and its isolation salt.
    """
    def __init__(self, now, gpu_seconds=600, host_seconds=1800):
        self.gpu_epoch = self.host_epoch = now
        self.gpu_seconds, self.host_seconds = gpu_seconds, host_seconds

    def due(self, now, pressure=False):
        if pressure or now - self.host_epoch >= self.host_seconds:
            return 'all'
        if now - self.gpu_epoch >= self.gpu_seconds:
            return 'gpu'
        return None

    def complete(self, scope, now):
        if scope not in {'gpu', 'all'}:
            raise ValueError('invalid cache cleanup scope')
        self.gpu_epoch = now
        if scope == 'all':
            self.host_epoch = now


def _cgroup_v2_reclaimable(stat_path):
    """Page cache the kernel can evict; counted as available, not as used."""
    if not stat_path.exists():
        return 0
    try:
        for line in stat_path.read_text().splitlines():
            name, _, raw = line.partition(' ')
            if name == 'inactive_file':
                return max(0, int(raw))
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_v1_reclaimable(stat_path):
    if not stat_path.exists():
        return 0
    try:
        for line in stat_path.read_text().splitlines():
            name, _, raw = line.partition(' ')
            if name == 'total_inactive_file':
                return max(0, int(raw))
    except (OSError, ValueError):
        pass
    return 0


def memory_snapshot():
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        values[key] = int(value.strip().split()[0]) * 1024
    if not {'MemTotal', 'MemAvailable'} <= values.keys():
        raise ValueError('incomplete host memory telemetry')
    total, available = values['MemTotal'], values['MemAvailable']
    if total <= 0 or not 0 <= available <= total:
        raise ValueError('invalid host memory telemetry')
    # cgroup v2: the container limit, not the physical server's RAM, is authoritative.
    limit_path = Path('/sys/fs/cgroup/memory.max')
    if limit_path.exists():
        limit = limit_path.read_text().strip()
        if limit != 'max':
            current = int(Path('/sys/fs/cgroup/memory.current').read_text())
            total = min(total, int(limit))
            # inactive_file is reclaimable page cache; counting it as consumed
            # rejects valid pools on hosts with large caches (observed on GPU
            # instances whose memory.current is dominated by file cache).
            available = min(available, max(0, int(limit) - current
                                           + _cgroup_v2_reclaimable(Path('/sys/fs/cgroup/memory.stat'))))
    else:
        legacy = Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')
        if legacy.exists():
            limit = int(legacy.read_text())
            current = int(Path('/sys/fs/cgroup/memory/memory.usage_in_bytes').read_text())
            total = min(total, limit)
            available = min(available, max(0, limit - current
                                           + _cgroup_v1_reclaimable(Path('/sys/fs/cgroup/memory/memory.stat'))))
    filesystem = None
    mounts = Path('/proc/self/mountinfo')
    if mounts.exists():
        for line in mounts.read_text().splitlines():
            before, separator, after = line.partition(' - ')
            if separator and len(before.split()) >= 5 and before.split()[4] == '/dev/shm':
                filesystem = after.split()[0] if after.split() else None
    return {'total_bytes': total, 'available_bytes': available, 'shm_filesystem': filesystem,
            'shm_free_bytes': shutil.disk_usage('/dev/shm').free}


def plan(config, memory=None):
    if config.cpu_kv_cache_gib == 0:
        return {'enabled': False, 'engine_options': {}}
    if not config.kv_retention_enabled:
        raise ValueError('CPU KV offload requires enabled KV retention')
    memory = memory_snapshot() if memory is None else memory
    if config.retention in ('zdr', 'kv') and memory.get('shm_filesystem') not in {'tmpfs', 'ramfs'}:
        raise ValueError('ZDR CPU KV requires verified RAM-backed /dev/shm; no disk fallback is allowed')
    # The KV pool is sized before the model loads. Reserve the PLE table first,
    # otherwise the pool and the resident table can independently fit while
    # their combined allocations exhaust host RAM.
    ple_bytes = 0
    engram = config.engram_config or {}
    if engram.get('cpu_offload', True) and not engram.get('disk_offload', False):
        from .optimization import declared_profile
        from .hardware import host_ngram_requirement
        profile = declared_profile(config)
        if profile is not None and profile.engram:
            estimate = host_ngram_requirement(profile, None, reserve_bytes=0)
            if estimate is not None:
                ple_bytes = estimate['host_ngram_bytes']
    cap = max(0, min(memory['total_bytes'] // 2,
                     memory['available_bytes'] - gib_bytes(host_reserve(config)) - ple_bytes,
                     int(memory['shm_free_bytes'] * .8)))
    budget = cap if config.cpu_kv_cache_gib is None else gib_bytes(config.cpu_kv_cache_gib)
    if budget < GIB or budget > cap:
        raise ValueError('CPU KV pool must fit RAM/cgroup and /dev/shm with reserve, minimum 1 GiB; enlarge shm or reduce the budget')
    connector = {'kv_connector': 'OffloadingConnector', 'kv_role': 'kv_both',
                 'kv_connector_extra_config': _connector_config(config, budget)}
    if config.session_kv_mode == 'observe':
        connector.update(kv_connector='SessionKVObservingConnector',
                         kv_connector_module_path='budian.session_kv_connector')
    return {'enabled': True, 'cpu_bytes': budget, 'reserved_ple_bytes': ple_bytes,
            'storage_medium': 'ram_backed_shm' if memory.get('shm_filesystem') in ('tmpfs', 'ramfs') else 'shm_unverified',
            'engine_options': {'kv_transfer_config': connector},
            'gpu_cycle_seconds': config.gpu_kv_cycle_seconds, 'host_cycle_seconds': config.host_kv_cycle_seconds,
            'semantics': 'native block offload/load and LRU, bounded pool with global generation cleanup'}


def _connector_config(config, budget):
    extra = {'cpu_bytes_to_use': budget, 'eviction_policy': 'lru', 'offload_prompt_only': False}
    if config.session_kv_mode == 'off':
        extra['spec_name'] = 'CPUOffloadingSpec'
        return extra
    extra.update({'spec_name': 'SessionKVOffloadingSpec',
                  'spec_module_path': 'budian.session_kv_spec',
                  'session_kv_mode': config.session_kv_mode,
                  'gpu_cycle_seconds': config.gpu_kv_cycle_seconds,
                  'host_cycle_seconds': config.host_kv_cycle_seconds})
    return extra


def gpu_utilization(config, devices):
    if config.cpu_kv_cache_gib == 0:
        target = gpu_target(config)
        if not devices:
            return target
        if any(not all(math.isfinite(g[k]) for k in ('free_mib', 'total_mib')) or
               g['total_mib'] <= 0 or not 0 <= g['free_mib'] <= g['total_mib'] for g in devices):
            raise ValueError('invalid GPU memory budget telemetry')
        result = min(target, *((g['free_mib'] - 2048) / g['total_mib'] for g in devices))
        if result <= 0:
            raise ValueError('insufficient available VRAM for the 2 GiB startup reserve')
        return result
    if not devices:
        raise ValueError('GPU capacity required to reserve VRAM for CPU KV mode')
    if any(not all(math.isfinite(g[k]) for k in ('free_mib', 'total_mib')) or
           g['total_mib'] <= 0 or not 0 <= g['free_mib'] <= g['total_mib'] for g in devices):
        raise ValueError('invalid GPU memory budget telemetry')
    ratios = [min(.9, (g['total_mib'] - 2048) / g['total_mib'],
                  (g['free_mib'] - 2048) / g['total_mib']) for g in devices]
    result = min(gpu_target(config), *ratios)
    if result <= 0:
        raise ValueError('insufficient available VRAM for the 2 GiB startup reserve')
    return result


def runtime_pressure(config):
    """Periodic admission guard, not an atomic guarantee against external allocations."""
    memory = memory_snapshot()
    fraction = .05 if config.serving_mode == 'ultra' else .1
    host = memory['available_bytes'] < gib_bytes(host_reserve(config)) or memory['available_bytes'] < memory['total_bytes'] * fraction
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.free', '--format=csv,noheader,nounits'],
                            check=True, capture_output=True, text=True, timeout=2)
    try:
        rows = [dict(index=int(r[0]), uuid=r[1].strip(), total_mib=float(r[2]), free_mib=float(r[3]))
                for r in csv.reader(io.StringIO(result.stdout), skipinitialspace=True)]
    except (IndexError, ValueError, csv.Error):
        raise ValueError('incomplete GPU memory telemetry') from None
    import os
    devices = selected_devices({'gpus': rows, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')})[:config.tensor_parallel_size]
    if len(devices) != config.tensor_parallel_size:
        raise ValueError('cannot identify GPUs for runtime reserve guard')
    if any(not all(math.isfinite(g[k]) for k in ('free_mib', 'total_mib')) or
           g['total_mib'] <= 0 or not 0 <= g['free_mib'] <= g['total_mib'] for g in devices):
        raise ValueError('invalid GPU memory telemetry')
    gpu = any(g['free_mib'] < 2048 or g['free_mib'] < g['total_mib'] * fraction for g in devices)
    return host or gpu

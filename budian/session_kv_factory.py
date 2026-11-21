"""Build a session-aware manager around a native vLLM manager.

Pure factory, no vLLM import: the out-of-tree spec calls it with the native
manager and the connector's extra config. Keeping it here lets the CPU audit
cover validation and fallback decisions.
"""
from .session_kv import SessionKVRegistry
from .session_kv_manager import MODES, SessionAwareManager
from .session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker

DEFAULT_MODE = 'observe'
DEFAULT_GPU_SECONDS = 600
DEFAULT_HOST_SECONDS = 1800


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if value != value or value in (float('inf'), float('-inf')):
        raise ValueError(f'{name} must be a finite number')
    return value


def _unbound(layer):
    def call(_values):
        raise RuntimeError(f'{layer} evictor is not bound; refusing destructive work')
    return call


def build_session_manager(native, extra_config, clock, evict_gpu=None, drop_cpu=None,
                          secret=None):
    """Return a ``SessionAwareManager`` or raise with a precise reason.

    ``observe`` needs no evictors. ``enforce`` requires both callables; the
    spec falls back to the native manager when this raises.
    """
    if not isinstance(extra_config, dict):
        raise ValueError('extra_config must be a dict')
    mode = extra_config.get('session_kv_mode', DEFAULT_MODE)
    if mode not in MODES:
        raise ValueError(f'session_kv_mode must be one of {MODES}')
    gpu_seconds = _number('gpu_cycle_seconds', extra_config.get('gpu_cycle_seconds', DEFAULT_GPU_SECONDS))
    host_seconds = _number('host_cycle_seconds', extra_config.get('host_cycle_seconds', DEFAULT_HOST_SECONDS))
    if gpu_seconds <= 0 or host_seconds <= 0 or gpu_seconds > 3600 or host_seconds > 3600:
        raise ValueError('cycle seconds must be positive and at most one hour')
    if host_seconds < gpu_seconds:
        raise ValueError('host cycle must not be shorter than the GPU cycle')
    max_age = extra_config.get('request_max_age_seconds')
    if max_age is not None:
        max_age = _number('request_max_age_seconds', max_age)
        if max_age <= 0:
            raise ValueError('request_max_age_seconds must be positive')
    buffer_limit = extra_config.get('key_buffer_limit', 32768)
    if isinstance(buffer_limit, bool) or not isinstance(buffer_limit, int) or buffer_limit <= 0:
        raise ValueError('key_buffer_limit must be a positive integer')
    if mode == 'enforce' and (evict_gpu is None or drop_cpu is None):
        raise ValueError('enforce mode requires both evict_gpu and drop_cpu')
    registry = SessionKVRegistry(clock, gpu_seconds=gpu_seconds, host_seconds=host_seconds)
    tracker = SessionRequestTracker(registry, clock, secret=secret)
    executor = SessionEvictionExecutor(registry, evict_gpu or _unbound('gpu'),
                                       drop_cpu or _unbound('cpu'), clock)
    return SessionAwareManager(native, tracker, executor, clock, mode=mode,
                               request_max_age_seconds=max_age, key_buffer_limit=buffer_limit)

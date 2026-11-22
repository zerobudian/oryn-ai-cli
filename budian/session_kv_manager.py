"""Session bookkeeping around a native vLLM OffloadingManager.

This is a pure delegation layer: every call is forwarded unchanged and the
native return value is preserved. It imports no vLLM symbol, so the CPU audit
can exercise every branch with a fake manager. Wiring it into an out-of-tree
OffloadingSpec still requires a vLLM environment and is not done here.

Session identity comes from ``req_context.kv_transfer_params[SESSION_KEY]``.
The tracker hashes it immediately; the raw value is never stored. The gateway
must overwrite or strip this key on client requests before the value reaches
the engine.
"""
import logging
import math

from .session_kv import SESSION_KEY
from .session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker

logger = logging.getLogger(__name__)

MAX_SESSION_LENGTH = 256
MODES = ('off', 'observe', 'enforce')

_REQUIRED = ('on_new_request', 'lookup', 'touch', 'prepare_load', 'complete_load',
             'prepare_store', 'complete_store', 'on_request_finished', 'on_schedule_end')


class SessionAwareManager:
    """Compose session tracking with a native OffloadingManager."""

    def __init__(self, native, tracker, executor, clock, hit_names=('HIT',), mode='enforce',
                 request_max_age_seconds=None, key_buffer_limit=32768):
        if not isinstance(tracker, SessionRequestTracker):
            raise ValueError('tracker must be a SessionRequestTracker')
        if not isinstance(executor, SessionEvictionExecutor):
            raise ValueError('executor must be a SessionEvictionExecutor')
        if not callable(clock):
            raise ValueError('clock must be callable')
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        if request_max_age_seconds is not None:
            if (isinstance(request_max_age_seconds, bool)
                    or not isinstance(request_max_age_seconds, (int, float))
                    or not math.isfinite(request_max_age_seconds)
                    or request_max_age_seconds <= 0):
                raise ValueError('request_max_age_seconds must be a positive finite number or None')
        if isinstance(key_buffer_limit, bool) or not isinstance(key_buffer_limit, int) or key_buffer_limit <= 0:
            raise ValueError('key_buffer_limit must be a positive integer')
        for name in _REQUIRED:
            if not callable(getattr(native, name, None)):
                raise ValueError(f'native manager is missing {name}()')
        if not isinstance(hit_names, tuple) or not hit_names:
            raise ValueError('hit_names must be a non-empty tuple')
        self._native = native
        self._tracker = tracker
        self._executor = executor
        self._clock = clock
        self._hit_names = hit_names
        self._mode = mode
        self._max_age = request_max_age_seconds
        self._buffer_limit = key_buffer_limit
        self._pending = {}
        self._last_observe_log = None
        self._counters = {'buffered_keys': 0, 'flushes': 0, 'observed_plans': 0,
                          'stale_requests': 0, 'observe_logs': 0}

    @property
    def mode(self):
        return self._mode

    def stats(self):
        return {'mode': self._mode, **dict(self._counters)}

    @property
    def registry(self):
        return self._tracker.registry

    @property
    def lock(self):
        return self._native.lock

    def __getattr__(self, name):
        # Transparently preserve the rest of the OffloadingManager surface
        # (reset_cache, get_stats, config_info, take_events, shutdown, ...).
        if name.startswith('_'):
            raise AttributeError(name)
        try:
            native = self.__dict__['_native']
        except KeyError:
            raise AttributeError(name) from None
        return getattr(native, name)

    @staticmethod
    def session(req_context):
        params = getattr(req_context, 'kv_transfer_params', None)
        if not isinstance(params, dict):
            return None
        value = params.get(SESSION_KEY)
        if value is None:
            return None
        if not isinstance(value, str) or len(value) > MAX_SESSION_LENGTH:
            raise ValueError('invalid session value')
        return value

    def on_new_request(self, req_context):
        if self._mode == 'off':
            return self._native.on_new_request(req_context)
        req_id = getattr(req_context, 'req_id', None)
        if not isinstance(req_id, str) or not req_id:
            raise ValueError('req_context must carry a request id')
        self._tracker.start(req_id, self.session(req_context), self._clock())
        return self._native.on_new_request(req_context)

    def _buffer(self, req_id, keys):
        if req_id is None or not keys:
            return
        buffer = self._pending.setdefault(req_id, {})
        before = len(buffer)
        for key in keys:
            buffer.setdefault(key, None)
        self._counters['buffered_keys'] += len(buffer) - before
        if len(buffer) >= self._buffer_limit:
            self._flush(req_id)

    def _flush(self, req_id, now=None):
        keys = self._pending.pop(req_id, None)
        if not keys:
            return
        self._tracker.touch(req_id, keys=tuple(keys), now=self._clock() if now is None else now)
        self._counters['flushes'] += 1

    def _flush_all(self, now=None):
        for req_id in list(self._pending):
            self._flush(req_id, now)

    def lookup(self, key, req_context):
        result = self._native.lookup(key, req_context)
        if self._mode == 'off':
            return result
        req_id = getattr(req_context, 'req_id', None)
        if req_id is not None and getattr(result, 'name', None) in self._hit_names:
            if self._tracker.digest_for(req_id) is None:
                return result
            self._tracker.note_activity(req_id, self._clock())
            self._buffer(req_id, (key,))
        return result

    def touch(self, keys, req_context):
        keys = tuple(keys)
        result = self._native.touch(keys, req_context)
        if self._mode == 'off':
            return result
        req_id = getattr(req_context, 'req_id', None)
        if req_id is not None:
            self._buffer(req_id, keys)
            self._tracker.note_activity(req_id, self._clock())
        return result

    def prepare_load(self, keys, req_context):
        keys = tuple(keys)
        if self._mode == 'off':
            return self._native.prepare_load(keys, req_context)
        req_id = getattr(req_context, 'req_id', None)
        if req_id is not None:
            self._tracker.pin(req_id)
        try:
            return self._native.prepare_load(keys, req_context)
        except BaseException:
            if req_id is not None:
                self._tracker.unpin(req_id)
            raise

    def complete_load(self, keys, req_context):
        keys = tuple(keys)
        result = self._native.complete_load(keys, req_context)
        if self._mode == 'off':
            return result
        req_id = getattr(req_context, 'req_id', None)
        if req_id is not None:
            self._tracker.unpin(req_id)
            self._buffer(req_id, keys)
            self._flush(req_id)
        return result

    def prepare_store(self, keys, req_context):
        return self._native.prepare_store(tuple(keys), req_context)

    def complete_store(self, keys, req_context):
        keys = tuple(keys)
        result = self._native.complete_store(keys, req_context)
        if self._mode == 'off':
            return result
        req_id = getattr(req_context, 'req_id', None)
        if req_id is not None:
            self._buffer(req_id, keys)
            self._flush(req_id)
        return result

    def on_request_finished(self, req_context):
        if self._mode == 'off':
            return self._native.on_request_finished(req_context)
        try:
            return self._native.on_request_finished(req_context)
        finally:
            req_id = getattr(req_context, 'req_id', None)
            if req_id is not None:
                self._flush(req_id)
                self._tracker.finish(req_id, self._clock())

    def on_schedule_end(self, context):
        result = self._native.on_schedule_end(context)
        if self._mode == 'off':
            return result
        if self._max_age is not None:
            now = self._clock()
            for req_id in self._tracker.stale(now, self._max_age):
                self._flush(req_id, now)
                self._tracker.finish(req_id, now)
                self._counters['stale_requests'] += 1
        self._flush_all()
        if self._mode == 'observe':
            plans = self._tracker.registry.expire(self._clock(), plan_only=True)
            self._counters['observed_plans'] += len(plans)
            # Rate-limited proof that observe mode is actually tracking; the
            # counts themselves never carry session values or content.
            if plans and (self._last_observe_log is None or self._clock() - self._last_observe_log >= 60):
                logger.info('session KV observe: %d due plans, %d total', len(plans), self._counters['observed_plans'])
                self._last_observe_log = self._clock()
                self._counters['observe_logs'] += 1
            return result
        # The native scheduler calls this while holding ``manager.lock``, which
        # is the safe point the executor expects for destructive work.
        self._executor.sweep(self._clock())
        return result

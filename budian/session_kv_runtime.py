"""Session-aware KV runtime: request mapping and safe-point eviction.

The layer is deliberately engine-agnostic. A connector adapter supplies the
native manager, the block-pool eviction callable and the CPU chunk drop
callable; this module owns the mapping between engine request ids and opaque
session digests, the safety re-checks and the result bookkeeping.

It imports no vLLM symbol, so the CPU audit can exercise every branch.
GPU behaviour (D2H/H2D equivalence, mixed layouts, hit benefit) is not
verified by these tests and must be reported separately.
"""
import hashlib
import hmac
import math
import secrets

from .session_kv import SessionKVRegistry

EVICTIONS = ('gpu', 'cpu')


class SessionRequestTracker:
    """Map engine request ids to opaque session digests.

    A request without a non-empty session is isolated: it gets no registry
    record and therefore can never reuse another request's cache. The raw
    session value is never stored; only its keyed digest is.
    """

    def __init__(self, registry, clock, secret=None):
        if not isinstance(registry, SessionKVRegistry):
            raise ValueError('registry must be a SessionKVRegistry')
        if not callable(clock):
            raise ValueError('clock must be callable')
        self._registry = registry
        self._clock = clock
        self._secret = secret if secret is not None else secrets.token_bytes(32)
        if not isinstance(self._secret, (bytes, bytearray)) or not self._secret:
            raise ValueError('secret must be non-empty bytes')
        self._requests = {}
        self._started = {}
        self._counters = {'started': 0, 'isolated': 0, 'finished': 0, 'hits': 0, 'stale': 0}

    def digest(self, session):
        if not isinstance(session, str):
            raise ValueError('session must be a string')
        return hmac.new(bytes(self._secret), session.encode('utf-8'), hashlib.sha256).hexdigest()

    @property
    def registry(self):
        return self._registry

    @staticmethod
    def _req_id(req_id):
        if not isinstance(req_id, str) or not req_id or len(req_id) > 256:
            raise ValueError('request id must be a non-empty string of at most 256 characters')
        return req_id

    def start(self, req_id, session=None, now=None):
        """Register a request. Returns its digest, or None when isolated.

        Repeating ``start`` for the same active request and the same session is
        idempotent, so an engine retry cannot break the connector. Binding the
        same request id to a different session is a programming error.
        """
        req_id = self._req_id(req_id)
        stamp = self._stamp(now)
        isolated = session is None or not session.strip()
        if req_id in self._requests:
            if isolated:
                if self._requests[req_id] is not None:
                    raise ValueError('request id is already active for a session')
                return None
            digest = self.digest(session)
            if self._requests[req_id] != digest:
                raise ValueError('request id is already active for another session')
            return digest
        if isolated:
            self._requests[req_id] = None
            self._started[req_id] = stamp
            self._counters['isolated'] += 1
            return None
        digest = self.digest(session)
        self._registry.begin(digest, now)
        self._requests[req_id] = digest
        self._started[req_id] = stamp
        self._counters['started'] += 1
        return digest

    def _stamp(self, now):
        value = self._clock() if now is None else now
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('now must be a finite number')
        return float(value)

    def stale(self, now=None, max_age=None):
        """Return request ids active for at least ``max_age`` seconds."""
        if isinstance(max_age, bool) or not isinstance(max_age, (int, float)) or not math.isfinite(max_age) or max_age <= 0:
            raise ValueError('max_age must be a positive finite number')
        now = self._stamp(now)
        return [req_id for req_id, started in self._started.items() if now - started >= max_age]

    def hit(self, req_id, claims=(), keys=(), now=None):
        """Record a real cache hit for this request's session."""
        digest = self._requests.get(req_id)
        if digest is None:
            return None
        record = self._registry.hit(digest, claims, now, keys)
        self._counters['hits'] += 1
        return record

    def touch(self, req_id, claims=(), keys=(), now=None):
        """Merge incremental activity from a connector lookup or load."""
        digest = self._requests.get(req_id)
        if digest is None:
            return None
        record = self._registry.touch(digest, claims, now, keys)
        self._counters['hits'] += 1
        return record

    def note_activity(self, req_id, now=None):
        """O(1) activity update for per-key connector lookups."""
        digest = self._requests.get(req_id)
        if digest is None:
            return None
        return self._registry.note_activity(digest, now)

    def pin(self, req_id):
        digest = self._requests.get(req_id)
        if digest is not None:
            self._registry.pin(digest)

    def unpin(self, req_id):
        digest = self._requests.get(req_id)
        if digest is not None:
            self._registry.unpin(digest)

    def finish(self, req_id, now=None):
        digest = self._requests.pop(req_id, None)
        self._started.pop(req_id, None)
        if digest is not None:
            self._registry.finish(digest, now)
            self._counters['finished'] += 1

    def digest_for(self, req_id):
        return self._requests.get(req_id)

    def is_active(self, req_id):
        """Distinguish an isolated active request from an unknown request."""
        return req_id in self._requests

    def invalidate_all(self):
        """Forget request bindings after the native cache generation resets."""
        self._requests.clear()
        self._started.clear()

    def stats(self):
        return {'active_requests': len(self._requests), **dict(self._counters)}


class SessionEvictionExecutor:
    """Execute registry plans at a scheduler safe point.

    ``evict_gpu`` receives a set of block ids, ``drop_cpu`` receives a tuple of
    offload keys. ``is_active`` is re-checked immediately before each call; a
    plan that touches an active block is skipped and stays due.
    """

    def __init__(self, registry, evict_gpu, drop_cpu, clock, is_active=None, lock=None, max_batch=64,
                 permanent_exceptions=(MemoryError,)):
        if not isinstance(registry, SessionKVRegistry):
            raise ValueError('registry must be a SessionKVRegistry')
        for name, value in (('evict_gpu', evict_gpu), ('drop_cpu', drop_cpu), ('clock', clock)):
            if not callable(value):
                raise ValueError(f'{name} must be callable')
        if is_active is not None and not callable(is_active):
            raise ValueError('is_active must be callable when provided')
        if lock is not None and not all(callable(getattr(lock, name, None)) for name in ('__enter__', '__exit__')):
            raise ValueError('lock must be a context manager')
        if isinstance(max_batch, bool) or not isinstance(max_batch, int) or max_batch <= 0:
            raise ValueError('max_batch must be a positive integer')
        if not isinstance(permanent_exceptions, tuple) or not permanent_exceptions:
            raise ValueError('permanent_exceptions must be a non-empty tuple')
        for cls in permanent_exceptions:
            if not isinstance(cls, type) or not issubclass(cls, BaseException):
                raise ValueError('permanent_exceptions must contain exception classes')
        self._registry = registry
        self._evict_gpu = evict_gpu
        self._drop_cpu = drop_cpu
        self._clock = clock
        self._is_active = is_active
        self._lock = lock
        self._max_batch = max_batch
        self._permanent = permanent_exceptions
        self._counters = {'gpu': 0, 'cpu': 0, 'skipped': 0, 'failed': 0, 'permanent': 0, 'batches': 0}

    def _active(self, block_ids):
        return self._is_active is not None and any(self._is_active(block_id) for block_id in block_ids)

    def _run(self, plan, now):
        # Planning happens before acquiring the optional scheduler lock. A
        # request may have started, finished or hit the cache in between.
        if not self._registry.plan_is_current(plan):
            return 'skipped'
        if plan.layer == 'gpu':
            if self._active(plan.block_ids):
                return 'skipped'
            self._evict_gpu(set(plan.block_ids))
        else:
            self._drop_cpu(tuple(plan.keys))
        self._registry.complete(plan, True, now)
        self._counters[plan.layer] += 1
        return 'executed'

    def sweep(self, now=None, pressure=False):
        """Execute up to ``max_batch`` plans. Returns counters for this pass."""
        plans = self._registry.expire(now, pressure)
        result = {'planned': len(plans), 'executed': 0, 'skipped': 0, 'failed': 0, 'permanent': 0}
        for plan in plans[:self._max_batch]:
            if now is None:
                now = self._clock()
            try:
                if self._lock is None:
                    outcome = self._run(plan, now)
                else:
                    with self._lock:
                        outcome = self._run(plan, now)
            except Exception as exc:
                retryable = not isinstance(exc, self._permanent)
                self._registry.complete(plan, False, now, retryable=retryable)
                if retryable:
                    self._counters['failed'] += 1
                    result['failed'] += 1
                else:
                    self._counters['permanent'] += 1
                    result['permanent'] += 1
                continue
            if outcome == 'skipped':
                self._counters['skipped'] += 1
                result['skipped'] += 1
            else:
                result['executed'] += 1
        self._counters['batches'] += 1
        return result

    def stats(self):
        return dict(self._counters)

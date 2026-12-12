"""Session bookkeeping around a native vLLM OffloadingManager.

This is a delegation layer: every call is forwarded unchanged and the native
return value is preserved. It imports no vLLM symbol, so the CPU audit can
exercise every branch with a fake manager. Wiring it into an out-of-tree
OffloadingSpec still requires a vLLM environment and is not done here.

Two engine protocols are supported (vLLM ``1c6a23c`` vs older tags):

* ``step``: the scheduler commits lookups with ``commit_hits()`` and completes
  every transfer through ``manager.on_step_end(StepEndContext(...))``; it no
  longer calls ``complete_load()``/``complete_store()`` directly
  (``vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py:1068,
  1787``). ``prepare_store`` carries a keyword-only ``trigger: StoreTrigger``
  and ``complete_store`` a keyword-only ``trigger``/``success``
  (``vllm/v1/kv_offload/cpu/manager.py:305,491``). Session accounting must
  read the transfers in ``on_step_end`` or it is silently bypassed.
* ``legacy``: the scheduler calls ``touch()`` and ``complete_load()``/
  ``complete_store()`` itself (old ``scheduler.py:2085-2087``); those overrides
  keep the original bookkeeping as a fallback.

Session identity comes from ``req_context.kv_transfer_params[SESSION_KEY]``.
The tracker hashes it immediately; the raw value is never stored. The gateway
must overwrite or strip this key on client requests before the value reaches
the engine.

Hybrid models (e.g. Qwen4: 30 GDN layers + the PLE short_conv layer, both
``MambaSpec``; ``vllm/models/qwen4_exp/nvidia/model.py:1008-1022``) offload
recurrent state as whole state chunks, not as token-position KV chunks. The
native offloading scheduler offers those keys through the same callbacks, so
``skip_groups`` excludes them from session accounting by key group index: a
session TTL plan must never treat a recurrent state block as a removable KV
chunk, and this module does not claim session support for Mamba state.
"""
import inspect
import logging
import math
from collections import deque

from .session_kv import SESSION_KEY
from .session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker

logger = logging.getLogger(__name__)

MAX_SESSION_LENGTH = 256
MODES = ('off', 'observe', 'enforce')
# A finished request's last store transfer may be reported by on_step_end after
# on_request_finished (the new protocol explicitly allows it), so remember a
# bounded number of request-id -> session-digest pairs to keep that ownership.
FINISHED_DIGEST_LIMIT = 1024
# Chunks withheld at finish because their transfer was still in flight are
# re-checked on the CPU side at later step boundaries. The original GPU block
# table may already be gone, so this is read-only observation, not proof of
# alias stability. Both the request count and the total chunk count are bounded.
LATE_COPY_LIMIT = 32
LATE_COPY_CHUNK_LIMIT = 2048
LATE_COPY_TTL_SECONDS = 120.0

# Both protocols keep these; the step protocol replaces touch/complete_* with
# commit_hits/on_step_end. A manager is classified as "step" by on_step_end().
_COMMON_REQUIRED = ('on_new_request', 'lookup', 'prepare_load', 'prepare_store',
                    'on_request_finished', 'on_schedule_end')
_LEGACY_REQUIRED = _COMMON_REQUIRED + ('touch', 'complete_load', 'complete_store')
_STEP_REQUIRED = _COMMON_REQUIRED + ('commit_hits', 'on_step_end')


def _accepts_keyword(function, name):
    """Whether ``function`` declares the keyword parameter ``name``."""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):  # builtins / C callables cannot introspect
        return False
    return name in parameters


def offload_group(key):
    """Group index of a vLLM OffloadKey, or None when it is not decodable.

    vLLM packs ``OffloadKey = block_hash + group_idx.to_bytes(4, "big")``
    (``vllm/v1/kv_offload/base.py:33-51``, new snapshot ``1c6a23c``). The group
    index is the original KV cache group id, so it matches
    ``OffloadingGroupConfig.group_id``. Keys that do not have that shape
    (a string/int key, or a stub in tests) cannot be classified.
    """
    if isinstance(key, (bytes, bytearray)) and len(key) > 4:
        return int.from_bytes(bytes(key[-4:]), 'big')
    return None


class SessionAwareManager:
    """Compose session tracking with a native OffloadingManager."""

    def __init__(self, native, tracker, executor, clock, hit_names=('HIT',), mode='enforce',
                 request_max_age_seconds=None, key_buffer_limit=32768, skip_groups=()):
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
        if not isinstance(hit_names, tuple) or not hit_names:
            raise ValueError('hit_names must be a non-empty tuple')
        self._step_protocol = callable(getattr(native, 'on_step_end', None))
        required = _STEP_REQUIRED if self._step_protocol else _LEGACY_REQUIRED
        for name in required:
            if not callable(getattr(native, name, None)):
                raise ValueError(f'native manager is missing {name}()')
        if not isinstance(skip_groups, (tuple, list)):
            raise ValueError('skip_groups must be a list of non-negative integers')
        groups = []
        for group in skip_groups:
            if isinstance(group, bool) or not isinstance(group, int) or group < 0:
                raise ValueError('skip_groups must be a list of non-negative integers')
            groups.append(group)
        self._native = native
        self._tracker = tracker
        self._executor = executor
        self._clock = clock
        self._hit_names = hit_names
        self._mode = mode
        self._max_age = request_max_age_seconds
        self._buffer_limit = key_buffer_limit
        self._skip_groups = frozenset(groups)
        self._native_has_touch = callable(getattr(native, 'touch', None))
        self._native_store_trigger = _accepts_keyword(native.prepare_store, 'trigger')
        self._native_store_drain = _accepts_keyword(native.prepare_store, 'drain')
        self._native_complete_trigger = _accepts_keyword(native.complete_store, 'trigger')
        self._native_complete_success = _accepts_keyword(native.complete_store, 'success')
        self._pending = {}
        self._finished = {}
        # Loads can finish after on_request_finished. Keep their exact record
        # until completion, independently of the bounded finished-ID cache.
        self._load_pins = {}
        # Store jobs may finish out of order. The scheduler completes the
        # deduplicated accepted key set and trigger returned by prepare_store.
        self._store_pins = {}
        # A read-only idle observation is emitted at most once per revision.
        self._idle_observed = {}
        # req_id -> (digest, record, generation, scheduler, chunks, captured_at)
        # Chunks were GPU-validated at finish; only CPU state is re-read later.
        self._late_copies = {}
        self._late_chunk_count = 0
        self._last_observe_log = None
        self._counters = {'buffered_keys': 0, 'flushes': 0, 'observed_plans': 0,
                          'stale_requests': 0, 'observe_logs': 0,
                          'committed_hits': 0, 'completed_loads': 0, 'completed_stores': 0,
                          'late_completions': 0, 'skipped_group_keys': 0,
                          'observed_cpu_copy_chunks': 0, 'cpu_copy_truncations': 0,
                          'cpu_copy_incomplete': 0, 'deferred_cpu_copy_chunks': 0,
                          'observed_late_cpu_copy_chunks': 0, 'late_copy_observations': 0,
                          'late_copy_drops': 0}

    @property
    def mode(self):
        return self._mode

    @property
    def protocol(self):
        """``step`` for vLLM 1c6a23c-style managers, ``legacy`` otherwise."""
        return 'step' if self._step_protocol else 'legacy'

    @property
    def skip_groups(self):
        return tuple(sorted(self._skip_groups))

    def stats(self):
        return {'mode': self._mode, 'protocol': self.protocol, **dict(self._counters)}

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
        if (any(key[0] == req_id for key in self._load_pins)
                or any(key[0] == req_id for key in self._store_pins)):
            raise ValueError('request id cannot be reused while a transfer is in flight')
        self._finished.pop(req_id, None)
        already_active = self._tracker.is_active(req_id)
        self._tracker.start(req_id, self.session(req_context), self._clock())
        try:
            return self._native.on_new_request(req_context)
        except BaseException:
            if not already_active:
                self._tracker.finish(req_id, self._clock())
            raise

    def _owned_keys(self, keys):
        """Drop keys of groups whose chunks are not session-owned token KV.

        ``skip_groups`` is populated by the spec for recurrent/Mamba state
        groups (or a one-chunk sliding window); see ``resolve_skip_groups``.
        Keys that cannot be classified are skipped conservatively whenever a
        skip list is active, because a mistaken owner would let a TTL plan
        evict state this module does not model.
        """
        keys = tuple(keys)
        if not self._skip_groups:
            return keys
        owned = []
        skipped = 0
        for key in keys:
            group = offload_group(key)
            if group is None or group in self._skip_groups:
                skipped += 1
                continue
            owned.append(key)
        if skipped:
            self._counters['skipped_group_keys'] += skipped
        return tuple(owned)

    def _buffer(self, req_id, keys):
        if req_id is None or not keys:
            return
        keys = self._owned_keys(keys)
        if not keys:
            return
        buffer = self._pending.setdefault(req_id, {})
        before = len(buffer)
        for key in keys:
            buffer.setdefault(key, None)
        self._counters['buffered_keys'] += len(buffer) - before
        if len(buffer) >= self._buffer_limit:
            self._flush(req_id)

    def _touch_session(self, req_id, keys, now=None):
        """Merge keys into the request's session, even after it finished.

        ``on_step_end`` may report a transfer after ``on_request_finished`` has
        already dropped the request from the tracker; the remembered digest
        keeps that ownership instead of silently losing it.
        """
        now = self._clock() if now is None else now
        digest = self._tracker.digest_for(req_id)
        if digest is not None:
            self._tracker.touch(req_id, keys=keys, now=now)
            return
        digest = self._finished.get(req_id)
        if digest is None:
            return
        # The tracker no longer maps this request id, so merge directly into
        # the registry for the remembered session digest.
        self._tracker.registry.touch(digest, keys=keys, now=now)
        self._counters['late_completions'] += 1

    def _flush(self, req_id, now=None):
        keys = self._pending.pop(req_id, None)
        if not keys:
            return
        self._touch_session(req_id, tuple(keys), now)
        self._counters['flushes'] += 1

    def _flush_all(self, now=None):
        for req_id in list(self._pending):
            self._flush(req_id, now)

    def _remember_late_copies(self, req_id, digest, record, scheduler, chunks):
        """Retain GPU-validated chunks for a later CPU-only re-check.

        The caller holds the native manager lock. Only full chunk descriptors
        validated at finish are kept, and both the request and total chunk
        counts are bounded. The original block table may be released as soon
        as the finish hook returns, so nothing here is re-read from the GPU.
        """
        if not chunks:
            return
        old = self._late_copies.pop(req_id, None)
        if old is not None:
            self._late_chunk_count -= len(old[4])
        capacity = LATE_COPY_CHUNK_LIMIT - self._late_chunk_count
        if capacity <= 0:
            self._counters['late_copy_drops'] += 1
            return
        chunks = tuple(chunks[:capacity])
        while len(self._late_copies) >= LATE_COPY_LIMIT:
            dropped = next(iter(self._late_copies))
            _entry = self._late_copies.pop(dropped)
            self._late_chunk_count -= len(_entry[4])
            self._counters['late_copy_drops'] += 1
        self._late_copies[req_id] = (digest, record, self._tracker.registry.generation,
                                     scheduler, chunks, self._clock())
        self._late_chunk_count += len(chunks)
        self._counters['deferred_cpu_copy_chunks'] += len(chunks)

    def _drop_late_copies(self, req_id, *, observed=False):
        entry = self._late_copies.pop(req_id, None)
        if entry is None:
            return
        self._late_chunk_count -= len(entry[4])
        if not observed:
            self._counters['late_copy_drops'] += 1

    def _confirm_late_copies(self):
        """Re-check CPU chunks for transfers that outlived their request.

        The caller holds the native manager lock and this runs on the scheduler
        thread. Failures only drop the observation; they never affect native
        offloading. Confirmed chunks are counted once and cannot authorize
        eviction because the GPU alias snapshot is no longer current.
        """
        if self._mode != 'observe' or not self._late_copies:
            return
        from .session_kv_copy_observation import observe_late_copies
        now = self._clock()
        for req_id, entry in list(self._late_copies.items()):
            digest, record, generation, scheduler, chunks, captured_at = entry
            if (self._tracker.registry.generation != generation
                    or self._tracker.registry.get(digest) is not record):
                self._drop_late_copies(req_id)
                continue
            if now - captured_at > LATE_COPY_TTL_SECONDS:
                self._drop_late_copies(req_id)
                continue
            try:
                confirmed, remaining, _reason = observe_late_copies(
                    self._native, scheduler, req_id, chunks)
            except Exception:  # noqa: BLE001 - observation must not break offloading
                self._drop_late_copies(req_id)
                continue
            if confirmed:
                self._counters['observed_late_cpu_copy_chunks'] += len(confirmed)
                self._counters['late_copy_observations'] += 1
            if remaining:
                self._late_copies[req_id] = (digest, record, generation, scheduler,
                                             remaining, captured_at)
                self._late_chunk_count -= len(chunks) - len(remaining)
            else:
                self._late_chunk_count -= len(chunks)
                del self._late_copies[req_id]

    def _expire_late_copies(self):
        """Cheap expiry for entries whose completion never reports a transfer."""
        if self._mode != 'observe' or not self._late_copies:
            return
        now = self._clock()
        for req_id, entry in list(self._late_copies.items()):
            digest, record, generation, _scheduler, _chunks, captured_at = entry
            if (self._tracker.registry.generation != generation
                    or self._tracker.registry.get(digest) is not record
                    or now - captured_at > LATE_COPY_TTL_SECONDS):
                self._drop_late_copies(req_id)

    def _record_load(self, keys, req_context, success=True):
        req_id = getattr(req_context, 'req_id', None)
        if req_id is None:
            return
        job = self._load_job(req_context)
        pending = self._load_pins.get(job)
        if not pending:
            return
        digest, record, _context = pending.popleft()
        if not pending:
            del self._load_pins[job]
        self._counters['completed_loads'] += 1
        # A rotation or explicit forget may have replaced the record. Never
        # unpin or claim keys for a newer session with a reused request ID.
        if digest is None or self._tracker.registry.get(digest) is not record:
            return
        self._tracker.registry.unpin(digest, self._clock())
        if success:
            owned = self._owned_keys(keys)
            if owned:
                self._tracker.registry.touch(digest, keys=owned, now=self._clock())
                if self._tracker.digest_for(req_id) != digest:
                    self._counters['late_completions'] += 1

    @staticmethod
    def _store_job(req_context, keys, trigger):
        # The pinned scheduler carries the same ReqContext object to the
        # completion. Its identity prevents a duplicate late completion from
        # consuming an identically named newer request's transfer.
        return req_context.req_id, id(req_context), trigger, frozenset(keys)

    def _load_job(self, req_context):
        return req_context.req_id, id(req_context) if self._step_protocol else None

    def _record_store(self, keys, req_context, *, trigger=None, success=True):
        req_id = getattr(req_context, 'req_id', None)
        if req_id is None:
            return
        self._counters['completed_stores'] += 1
        job = self._store_job(req_context, keys, trigger)
        pending = self._store_pins.get(job)
        if pending:
            digest, record, _context = pending.popleft()
            if not pending:
                del self._store_pins[job]
            if digest is None or self._tracker.registry.get(digest) is not record:
                return
            self._tracker.registry.unpin(digest, self._clock())
            if success:
                owned = self._owned_keys(keys)
                if owned:
                    self._tracker.registry.touch(digest, keys=owned, now=self._clock())
                    if self._tracker.digest_for(req_id) != digest:
                        self._counters['late_completions'] += 1
            return
        # Old manager versions and synthetic wrappers may not expose accepted
        # keys at prepare time. Never invent ownership for unmatched v1 jobs.
        if success and not self._step_protocol:
            self._buffer(req_id, keys)
            self._flush(req_id)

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

    def commit_hits(self, keys, req_context):
        """Commit-to-read hook added in vLLM ``1c6a23c``.

        Legacy managers have no ``commit_hits``; old schedulers keep using the
        per-key ``lookup`` path, so returning None here is the documented
        fallback rather than pretending a commit happened. An empty ``keys``
        releases a previous plan, so it must not create ownership.
        """
        keys = tuple(keys)
        native = getattr(self._native, 'commit_hits', None)
        if not callable(native):
            return None
        result = native(keys, req_context)
        if self._mode == 'off' or result is None or not keys:
            return result
        req_id = getattr(req_context, 'req_id', None)
        if req_id is not None:
            self._tracker.note_activity(req_id, self._clock())
            self._buffer(req_id, keys)
            self._counters['committed_hits'] += 1
        return result

    def touch(self, keys, req_context):
        keys = tuple(keys)
        result = self._native.touch(keys, req_context) if self._native_has_touch else None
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
        digest = self._tracker.digest_for(req_id) if req_id is not None else None
        record = self._tracker.registry.get(digest) if digest is not None else None
        if req_id is not None:
            self._tracker.pin(req_id)
        try:
            result = self._native.prepare_load(keys, req_context)
        except BaseException:
            if req_id is not None:
                self._tracker.unpin(req_id)
            raise
        if req_id is not None:
            job = self._load_job(req_context)
            self._load_pins.setdefault(job, deque()).append((digest, record, req_context))
        return result

    def complete_load(self, keys, req_context):
        keys = tuple(keys)
        result = self._native.complete_load(keys, req_context)
        if self._mode == 'off':
            return result
        self._record_load(keys, req_context)
        return result

    def prepare_store(self, keys, req_context, *, trigger=None, drain=False):
        """Forward the new keyword-only ``trigger: StoreTrigger``.

        vLLM ``1c6a23c`` always passes it as a keyword
        (``offloading/scheduler.py:232``); older managers keep the two-argument
        signature, which is why the forward is conditional on introspection.
        """
        keys = tuple(keys)
        kwargs = {}
        if self._native_store_trigger:
            kwargs['trigger'] = trigger
        if self._native_store_drain:
            kwargs['drain'] = drain
        elif drain:
            raise ValueError('native offloading manager does not support draining stores')
        result = self._native.prepare_store(keys, req_context, **kwargs)
        if self._mode != 'off' and result is not None:
            accepted = getattr(result, 'keys_to_store', None)
            req_id = getattr(req_context, 'req_id', None)
            if accepted and req_id is not None:
                accepted = tuple(dict.fromkeys(accepted))
                digest = self._tracker.digest_for(req_id)
                record = self._tracker.registry.get(digest) if digest is not None else None
                if digest is not None:
                    self._tracker.registry.pin(digest)
                job = self._store_job(req_context, accepted, trigger)
                self._store_pins.setdefault(job, deque()).append((digest, record, req_context))
        return result

    def complete_store(self, keys, req_context, *, trigger=None, success=True):
        keys = tuple(keys)
        kwargs = {}
        if self._native_complete_trigger:
            kwargs['trigger'] = trigger
        if self._native_complete_success:
            kwargs['success'] = success
        if kwargs:
            result = self._native.complete_store(keys, req_context, **kwargs)
        else:
            result = self._native.complete_store(keys, req_context)
        if self._mode == 'off':
            return result
        self._record_store(keys, req_context, trigger=trigger, success=success)
        return result

    def on_step_end(self, context):
        """Complete transfers at the new step boundary (``scheduler.py:1787``).

        The native manager finalizes its own bookkeeping first; the session
        layer then mirrors exactly the transfers it reported. A load transfer
        has ``trigger is None``; a store carries the ``StoreTrigger`` and its
        ``success`` flag. Legacy managers have no ``on_step_end`` and the old
        scheduler never calls it, so the call is a no-op fallback there.
        """
        native = getattr(self._native, 'on_step_end', None)
        result = native(context) if callable(native) else None
        if self._mode == 'off':
            return result
        for transfer in getattr(context, 'transfers', None) or ():
            req_context = getattr(transfer, 'req_context', None)
            keys = tuple(getattr(transfer, 'keys', ()) or ())
            if getattr(transfer, 'trigger', None) is None:
                self._record_load(keys, req_context, success=getattr(transfer, 'success', True))
            else:
                self._record_store(keys, req_context, trigger=transfer.trigger,
                                   success=getattr(transfer, 'success', True))
        # Native completion has already made successful stores readable, so the
        # CPU side can now be checked without touching the released GPU blocks.
        self._confirm_late_copies()
        return result

    def on_request_finished(self, req_context):
        if self._mode == 'off':
            return self._native.on_request_finished(req_context)
        req_id = getattr(req_context, 'req_id', None)
        try:
            return self._native.on_request_finished(req_context)
        finally:
            if req_id is not None:
                digest = self._tracker.digest_for(req_id)
                self._flush(req_id)
                self._tracker.finish(req_id, self._clock())
                if digest is not None:
                    self._finished[req_id] = digest
                    while len(self._finished) > FINISHED_DIGEST_LIMIT:
                        self._finished.pop(next(iter(self._finished)))

    def observe_finished_blocks(self, req_id, kv_manager, block_groups):
        """Observe still-bound GPU blocks; caller holds the native lock.

        This is only an alias snapshot, not proof of exclusive ownership or
        completed CPU transfer. It must never enable enforce by itself.
        """
        if self._mode != 'observe':
            return 0
        digest = self._tracker.digest_for(req_id) or self._finished.get(req_id)
        record = self._tracker.registry.get(digest) if digest is not None else None
        if record is None:
            return 0
        from .session_kv_capture import MAX_CLAIMS, capture_finished_blocks
        capacity = self._tracker.registry.remaining_claim_capacity(MAX_CLAIMS)
        claims = capture_finished_blocks(kv_manager, block_groups, self._skip_groups,
                                         self._tracker.registry.generation, max_claims=capacity)
        if claims:
            self._tracker.registry.touch(digest, claims=claims, now=self._clock())
        return len(claims)

    def observe_finished_cpu_copies(self, req_id, scheduler, kv_manager):
        """Count lock-scoped GPU/CPU mappings, without retaining them.

        Caller holds native manager.lock and runs before request block release.
        Counts are observation only and never authorize cache invalidation.
        """
        if self._mode != 'observe':
            return 0
        digest = self._tracker.digest_for(req_id) or self._finished.get(req_id)
        if digest is None or self._tracker.registry.get(digest) is None:
            return 0
        from .session_kv_copy_observation import observe_complete_copies
        result = observe_complete_copies(scheduler, self._native, kv_manager, req_id)
        self._counters['observed_cpu_copy_chunks'] += len(result.chunks)
        self._counters['cpu_copy_truncations'] += int(result.truncated)
        if result.incomplete_reasons:
            self._counters['cpu_copy_incomplete'] += 1
        if result.deferred:
            self._remember_late_copies(req_id, digest, self._tracker.registry.get(digest),
                                       scheduler, result.deferred)
        return len(result.chunks)

    def reset_cache(self):
        """Invalidate observed claims whenever native cache reset is attempted."""
        try:
            return self._native.reset_cache()
        finally:
            self._tracker.registry.rotate(self._tracker.registry.generation + 1)
            self._tracker.invalidate_all()
            self._pending.clear()
            self._finished.clear()
            self._idle_observed.clear()
            self._late_copies.clear()
            self._late_chunk_count = 0

    def _unobserved_deadlines(self):
        candidates = self._tracker.registry.observable_deadlines()
        live = {digest for digest, _revision, _deadline in candidates}
        self._idle_observed = {digest: revision for digest, revision in self._idle_observed.items()
                               if digest in live}
        return tuple((digest, revision, deadline) for digest, revision, deadline in candidates
                     if self._idle_observed.get(digest) != revision)

    def observe_idle_timeout(self):
        """Seconds to the next unseen idle observation; caller holds lock."""
        if self._mode != 'observe':
            return None
        candidates = self._unobserved_deadlines()
        if not candidates:
            return None
        return max(0.0, min(deadline for _, _, deadline in candidates) - self._clock())

    def observe_idle_due(self):
        """Record due observation counts without evicting; caller holds lock."""
        if self._mode != 'observe':
            return False
        now = self._clock()
        due = [(digest, revision) for digest, revision, deadline in self._unobserved_deadlines()
               if deadline <= now]
        for digest, revision in due:
            self._idle_observed[digest] = revision
        self._counters['observed_plans'] += len(due)
        if due and (self._last_observe_log is None or now - self._last_observe_log >= 60):
            logger.info('session KV observe: %d due plans, %d total', len(due), self._counters['observed_plans'])
            self._last_observe_log = now
            self._counters['observe_logs'] += 1
        return True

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
            self._expire_late_copies()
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

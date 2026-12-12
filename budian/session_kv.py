"""Per-session KV lifecycle policy.

This module only *plans* evictions. It never calls into vLLM, never touches a
block pool and never reads request content. The caller executes a plan at an
engine safe point and reports the result back with :meth:`SessionKVRegistry.complete`.

Invariants (see docs/session-kv-lifecycle.md):
  * active references and load/store windows are never planned for eviction;
  * claims from an older generation are dropped, never acted on;
  * a failed eviction keeps the record due instead of advancing its clock;
  * no plaintext session value or token is stored; optional prefix-hash alias
    snapshots are memory-only and excluded from repr, metrics and logs.
"""
from dataclasses import dataclass, field
import math

PHASES = ('gpu', 'cpu', 'expired')
LAYERS = ('gpu', 'cpu')
SESSION_KEY = '_oryn_session'


def _finite(name, value):
    if type(value) not in (int, float):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return value


@dataclass(frozen=True, slots=True)
class BlockClaim:
    """A physical block reported by the connector.

    The optional snapshot captures all aliases at observation time. It is
    retained only in memory and must never be emitted in logs or metrics.
    """
    block_id: int
    generation: int
    aliases: frozenset = field(default_factory=frozenset, repr=False)

    def __post_init__(self):
        if type(self.block_id) is not int or self.block_id < 0:
            raise ValueError('block_id must be a non-negative integer')
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError('generation must be a non-negative integer')
        if not isinstance(self.aliases, frozenset):
            raise ValueError('aliases must be an immutable snapshot')


@dataclass
class SessionRecord:
    digest: str
    generation: int
    claims: dict = field(default_factory=dict)
    offload_keys: dict = field(default_factory=dict)
    active_refs: int = 0
    pins: int = 0
    phase: str = 'gpu'
    last_hit: float = 0.0
    gpu_deadline: float = 0.0
    cpu_deadline: float = 0.0
    fail_count: int = 0
    blocked: bool = False
    revision: int = 0

    @property
    def busy(self):
        return self.active_refs > 0 or self.pins > 0


@dataclass(frozen=True)
class EvictionPlan:
    digest: str
    layer: str
    generation: int
    block_ids: tuple = ()
    keys: tuple = ()
    reason: str = 'idle'
    revision: int = 0


class SessionKVRegistry:
    """Bounded, deterministic session/block bookkeeping."""

    def __init__(self, clock, gpu_seconds=600, host_seconds=1800, limit=256, generation=0):
        if not callable(clock):
            raise ValueError('clock must be callable')
        for name, value in (('gpu_seconds', gpu_seconds), ('host_seconds', host_seconds)):
            value = _finite(name, value)
            if value <= 0 or value > 3600:
                raise ValueError(f'{name} must be positive and at most one hour')
        if _finite('gpu_seconds', gpu_seconds) > _finite('host_seconds', host_seconds):
            raise ValueError('host_seconds must not be shorter than gpu_seconds')
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError('limit must be a positive integer')
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError('generation must be a non-negative integer')
        self._clock = clock
        self._gpu_seconds = float(gpu_seconds)
        self._host_seconds = float(host_seconds)
        self._limit = limit
        self._generation = generation
        self._records = {}
        self._revision = 0
        self._next_deadline = float('inf')
        self._expired = 0
        self._blocked = 0
        self._counters = {'gpu_evictions': 0, 'cpu_evictions': 0,
                          'failed_evictions': 0, 'blocked_total': 0, 'dropped_claims': 0}

    @property
    def generation(self):
        return self._generation

    def _bump(self, record):
        # Registry-wide monotonic revisions also distinguish a forgotten and
        # subsequently recreated session with the same digest and generation.
        self._revision += 1
        record.revision = self._revision

    def plan_is_current(self, plan):
        """Recheck a planned eviction while holding the scheduler's state lock."""
        record = self._records.get(plan.digest)
        return bool(record is not None and not record.busy and not record.blocked
                    and plan.generation == self._generation == record.generation
                    and record.phase == plan.layer and record.revision == plan.revision)

    def _advance(self, record):
        """Lower the cached earliest deadline; never moves it later."""
        if record.phase == 'expired' or record.busy or record.blocked:
            return
        deadline = record.gpu_deadline if record.phase == 'gpu' else record.cpu_deadline
        if deadline < self._next_deadline:
            self._next_deadline = deadline

    def _recompute_deadline(self):
        self._next_deadline = min(
            (record.gpu_deadline if record.phase == 'gpu' else record.cpu_deadline
             for record in self._records.values()
             if record.phase != 'expired' and not record.busy and not record.blocked),
            default=float('inf'))

    def _now(self, now):
        value = self._clock() if now is None else now
        return _finite('now', value)

    @staticmethod
    def _digest(digest):
        if not isinstance(digest, str) or not digest or len(digest) > 256:
            raise ValueError('session digest must be a non-empty string of at most 256 characters')
        return digest

    @staticmethod
    def _keys(keys):
        result = tuple(keys)
        for key in result:
            if isinstance(key, bool) or not isinstance(key, (str, bytes, int)):
                raise ValueError('offload keys must be non-empty strings, bytes or integers')
            if key == '' or key == b'':
                raise ValueError('offload keys must be non-empty strings, bytes or integers')
        return result

    def get(self, digest):
        return self._records.get(digest)

    def observable_deadlines(self):
        """Snapshot idle plans for observation; no cache state is changed.

        The caller must hold the same lock used for the registry. Records
        without a real GPU claim or CPU key cannot produce a plan.
        """
        result = []
        for record in self._records.values():
            if record.busy or record.blocked or record.generation != self._generation:
                continue
            if record.phase == 'gpu' and any(
                    claim.generation == self._generation for claim in record.claims.values()):
                deadline = record.gpu_deadline
            elif record.phase == 'cpu' and record.offload_keys:
                deadline = record.cpu_deadline
            else:
                continue
            result.append((record.digest, record.revision, deadline))
        return tuple(result)

    def remaining_claim_capacity(self, limit):
        """Bound all sessions' in-memory GPU alias snapshots together."""
        if type(limit) is not int or limit < 0:
            raise ValueError('claim capacity must be a non-negative integer')
        return max(0, limit - sum(len(record.claims) for record in self._records.values()))

    def begin(self, digest, now=None):
        """Start a request. Returns the record so callers can read deadlines."""
        digest = self._digest(digest)
        now = self._now(now)
        record = self._records.get(digest)
        if record is None:
            record = SessionRecord(digest=digest, generation=self._generation,
                                   last_hit=now, gpu_deadline=now + self._gpu_seconds,
                                   cpu_deadline=now + self._host_seconds)
            self._records[digest] = record
        elif record.phase == 'expired':
            # A new request restarts the session; old claims are gone.
            record.phase = 'gpu'
            record.claims = {}
            record.offload_keys = {}
            record.last_hit = now
            record.gpu_deadline = now + self._gpu_seconds
            record.cpu_deadline = now + self._host_seconds
            record.fail_count = 0
            self._expired = max(0, self._expired - 1)
        record.active_refs += 1
        self._bump(record)
        if record.active_refs == 1:
            self._advance(record)
        return record

    def finish(self, digest, now=None):
        """End a request; the GPU idle clock starts from the later of hit/end."""
        record = self._records.get(digest)
        if record is None:
            return
        record.active_refs = max(0, record.active_refs - 1)
        self._bump(record)
        if record.active_refs == 0 and record.pins == 0 and record.phase != 'expired':
            now = self._now(now)
            if record.phase == 'cpu':
                record.cpu_deadline = max(record.last_hit, now) + self._host_seconds
            else:
                record.gpu_deadline = max(record.last_hit, now) + self._gpu_seconds
            self._advance(record)

    def pin(self, digest):
        record = self._records.get(digest)
        if record is not None:
            record.pins += 1
            self._bump(record)

    def unpin(self, digest, now=None):
        record = self._records.get(digest)
        if record is not None:
            record.pins = max(0, record.pins - 1)
            self._bump(record)
            if record.pins == 0 and record.active_refs == 0 and record.phase != 'expired':
                now = self._now(now)
                if record.phase == 'cpu':
                    record.cpu_deadline = max(record.last_hit, now) + self._host_seconds
                else:
                    record.gpu_deadline = max(record.last_hit, now) + self._gpu_seconds
                self._advance(record)

    def _merge(self, record, claims, keys):
        for claim in claims:
            if claim.generation != self._generation:
                self._counters['dropped_claims'] += 1
                continue
            record.claims[claim.block_id] = claim
        for key in keys:
            record.offload_keys.setdefault(key, None)

    def hit(self, digest, claims=(), now=None, keys=()):
        """Record a prefix hit or a successful CPU load.

        Ownership merges instead of replacing, so two concurrent requests in
        one session cannot drop each other's blocks. Claims from an older
        generation are ignored. ``keys`` are the connector's CPU chunk
        identifiers, a separate namespace from block ids.
        """
        digest = self._digest(digest)
        now = self._now(now)
        claims = tuple(claims)
        keys = self._keys(keys)
        record = self._records.get(digest)
        if record is None:
            record = SessionRecord(digest=digest, generation=self._generation)
            self._records[digest] = record
        if record.phase == 'expired':
            record.phase = 'gpu'
            record.claims = {}
            record.offload_keys = {}
            self._expired = max(0, self._expired - 1)
        self._merge(record, claims, keys)
        record.generation = self._generation
        record.last_hit = now
        record.gpu_deadline = now + self._gpu_seconds
        record.cpu_deadline = now + self._host_seconds
        if record.claims or record.offload_keys:
            record.phase = 'gpu'
        record.fail_count = 0
        self._bump(record)
        self._advance(record)
        return record

    def touch(self, digest, claims=(), now=None, keys=()):
        """Record incremental activity without discarding prior ownership.

        Connector lookups arrive per key, so a single hit must merge into the
        record instead of replacing the blocks an earlier hit established.
        """
        digest = self._digest(digest)
        now = self._now(now)
        record = self._records.get(digest)
        if record is None:
            return None
        self._merge(record, tuple(claims), self._keys(keys))
        record.last_hit = now
        record.gpu_deadline = now + self._gpu_seconds
        record.cpu_deadline = now + self._host_seconds
        if record.claims or record.offload_keys:
            record.phase = 'gpu'
        record.fail_count = 0
        self._bump(record)
        self._advance(record)
        return record

    def note_activity(self, digest, now=None):
        """Mark real activity in O(1) without merging ownership.

        Connector lookups arrive per key; calling this once per key must not
        copy the claim map or rebuild the key tuple. The cached earliest
        deadline is a lower bound, so moving this record's deadlines forward
        needs no update here; a later sweep recomputes it.
        """
        record = self._records.get(digest)
        if record is None:
            return None
        now = self._now(now)
        record.last_hit = now
        record.gpu_deadline = now + self._gpu_seconds
        record.cpu_deadline = now + self._host_seconds
        record.fail_count = 0
        self._bump(record)
        return record

    def expire(self, now=None, pressure=False, plan_only=False):
        """Return plans for sessions that are due, oldest first.

        ``pressure`` also releases sessions that are not idle-due yet. Busy
        sessions and records already in the expired phase never produce a plan.
        ``plan_only`` performs no bookkeeping or pruning, so an observe-mode
        caller cannot change any record's phase.
        """
        now = self._now(now)
        # An expired session is unreachable; keeping its record would grow the
        # registry without bound and skew the overflow calculation.
        if self._expired and not plan_only:
            for digest in [name for name, record in self._records.items()
                           if record.phase == 'expired' and not record.busy]:
                del self._records[digest]
                self._expired -= 1
            self._expired = max(0, self._expired)
        if not pressure and now < self._next_deadline and len(self._records) - self._blocked <= self._limit:
            return []
        due = []
        for record in self._records.values():
            if record.busy or record.blocked or record.phase == 'expired':
                continue
            if record.phase == 'gpu':
                if pressure or now >= record.gpu_deadline:
                    layer = 'gpu'
                else:
                    continue
            elif record.phase == 'cpu':
                if pressure or now >= record.cpu_deadline:
                    layer = 'cpu'
                else:
                    continue
            else:
                continue
            ids = tuple(sorted(claim.block_id for claim in record.claims.values()
                               if claim.generation == self._generation))
            if layer == 'gpu':
                if not ids:
                    # Nothing cached on GPU: moving to the CPU phase is
                    # bookkeeping, not an eviction, and must not be reported.
                    if plan_only:
                        continue
                    record.phase = 'cpu'
                    self._bump(record)
                    record.gpu_deadline = now
                    record.cpu_deadline = now + self._host_seconds
                    continue
                due.append(EvictionPlan(digest=record.digest, layer='gpu',
                                        generation=self._generation, block_ids=ids,
                                        reason='pressure' if pressure else 'idle', revision=record.revision))
            else:
                if not record.offload_keys:
                    if plan_only:
                        continue
                    record.phase = 'expired'
                    self._bump(record)
                    self._expired += 1
                    continue
                due.append(EvictionPlan(digest=record.digest, layer='cpu',
                                        generation=self._generation,
                                        keys=tuple(record.offload_keys),
                                        reason='pressure' if pressure else 'idle', revision=record.revision))
        due.sort(key=lambda plan: (self._records[plan.digest].last_hit, plan.digest))
        overflow = len(self._records) - self._blocked - self._limit
        if overflow > 0:
            planned = {plan.digest for plan in due}
            extra = sorted((r for r in self._records.values()
                            if not r.busy and not r.blocked and r.phase != 'expired' and r.digest not in planned),
                           key=lambda r: (r.last_hit, r.digest))
            for record in extra[:overflow]:
                payload = ({'block_ids': tuple(sorted(claim.block_id for claim in record.claims.values()
                                                      if claim.generation == self._generation))}
                           if record.phase == 'gpu' else {'keys': tuple(record.offload_keys)})
                due.append(EvictionPlan(digest=record.digest, layer=record.phase,
                                        generation=self._generation,
                                        reason='overflow', revision=record.revision, **payload))
        if not plan_only:
            self._recompute_deadline()
        return due

    def complete(self, plan, success, now=None, retryable=True):
        """Apply the result of executing ``plan``.

        A failed plan leaves the record due: deadlines are not advanced and the
        caller must keep admission closed for that session until it succeeds.
        A non-retryable failure marks the record blocked instead of retrying it
        forever; recovery requires a generation rotation.
        """
        if not isinstance(plan, EvictionPlan) or plan.layer not in LAYERS:
            raise ValueError('invalid eviction plan')
        if not isinstance(retryable, bool):
            raise ValueError('retryable must be boolean')
        record = self._records.get(plan.digest)
        if record is None:
            return
        now = self._now(now)
        if plan.generation != self._generation or record.generation != self._generation:
            self._counters['dropped_claims'] += 1
            return
        if not self.plan_is_current(plan):
            return
        if not success:
            record.fail_count += 1
            self._bump(record)
            self._counters['failed_evictions'] += 1
            if not retryable:
                if not record.blocked:
                    self._counters['blocked_total'] += 1
                    self._blocked += 1
                record.blocked = True
                self._recompute_deadline()
            return
        if plan.layer == 'gpu' and record.phase != 'gpu':
            return
        if plan.layer == 'cpu' and record.phase != 'cpu':
            return
        record.fail_count = 0
        self._bump(record)
        if plan.layer == 'gpu':
            record.phase = 'cpu'
            record.claims = {}
            record.gpu_deadline = now
            # Host retention starts when the GPU phase actually ends, not at
            # the last hit. Delayed/pressure evictions therefore get a full
            # host window measured from their successful transition.
            record.cpu_deadline = now + self._host_seconds
            self._counters['gpu_evictions'] += 1
            self._advance(record)
        else:
            record.phase = 'expired'
            record.claims = {}
            record.offload_keys = {}
            record.cpu_deadline = now
            self._expired += 1
            self._counters['cpu_evictions'] += 1
            self._recompute_deadline()

    def forget(self, digest):
        """Drop a record after its generation became unreachable."""
        record = self._records.pop(digest, None)
        if record is not None:
            if record.phase == 'expired':
                self._expired = max(0, self._expired - 1)
            if record.blocked:
                self._blocked = max(0, self._blocked - 1)
            self._recompute_deadline()
        return record

    def rotate(self, generation):
        """Increment the generation; every existing claim becomes unreachable."""
        if isinstance(generation, bool) or not isinstance(generation, int) or generation <= self._generation:
            raise ValueError('generation must increase')
        self._generation = generation
        self._records.clear()
        self._expired = 0
        self._blocked = 0
        self._next_deadline = float('inf')

    def stats(self):
        phases = {'gpu': 0, 'cpu': 0, 'expired': 0}
        active = 0
        for record in self._records.values():
            phases[record.phase] += 1
            active += record.busy
        return {'records': len(self._records), 'busy_records': active,
                'phases': phases, 'blocked_records': self._blocked, **dict(self._counters)}

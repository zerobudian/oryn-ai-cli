"""Read-only, hash-bound GPU block to CPU chunk observations.

The caller must be on the vLLM scheduler thread and hold the native manager's
lock throughout this call. Returned values describe that instant only; they do
not reserve CPU chunks, establish session ownership or authorize eviction. In
particular Qwen4 QSA connector compatibility has not been validated on GPU.
"""
from dataclasses import dataclass, field

from .session_kv_cpu import _CHUNK_SHA256, _LRU_SHA256, _MANAGER_SHA256, _matches_source
from .session_kv_gpu import _BLOCK_SHA256, _POOL_OBSERVE_PATCH_SHA256, _POOL_SHA256


_SCHEDULER_SHA256 = '209d684b70369746074a24c8c722fce87dddd12fffeb97826dd2f422a29e07b6'
_STATE_SHA256 = '5866a68b903a9bd1fe12bf623725e91f2fe2c1552cb405bab31fac403f8b90a2'
_KV_MANAGER_SHA256 = 'f11678f289472cf4cdad98802b4c01a9020cb4503852b2cafd225942a32f0979'
# TransferJob/TransferJobStatus fields (fences, keys, request id) are read here.
_JOB_SHA256 = 'ca4e5a30f63963e9019e6cf83d9c084bc35ad61b17f1cccea167afa3f4035f33'
MAX_CHUNKS = 1024


@dataclass(frozen=True, slots=True)
class ChunkCopy:
    group_id: int
    chunk_index: int
    block_ids: tuple
    # Prefix hashes can associate content and must never enter logs or metrics.
    cpu_key: bytes = field(repr=False)
    block_hashes: tuple = field(repr=False)


@dataclass(frozen=True, slots=True)
class CopyObservation:
    chunks: tuple
    truncated: bool
    # Labels only: they never carry a key, block hash or request identifier.
    incomplete_reasons: tuple = ()
    # Fully GPU-validated chunks withheld by attributable pending work. A
    # later read-only pass may confirm their CPU side; they never authorize
    # eviction and do not prove GPU alias stability after request finish.
    deferred: tuple = ()
    # A lock-scoped observation is never itself an authorization to evict.
    eviction_authorized: bool = False


@dataclass(frozen=True, slots=True)
class _PendingWork:
    """Per-key/per-block transfer attribution for one scheduler snapshot."""

    key_jobs: dict
    block_jobs: dict
    request_jobs: frozenset
    global_reason: str | None = None


def _pending_work(scheduler, request_id, state):
    """Map live transfers to keys and fenced blocks.

    The pinned ``_block_id_to_pending_jobs`` index is explicitly documented as
    incomplete for ordinary stores before request finish, so the job records
    are the primary source. The index is merged conservatively: an entry whose
    job is no longer attributable marks its blocks as pending rather than
    assuming they are free.
    """
    jobs = getattr(scheduler, '_job_statuses', None)
    index = getattr(scheduler, '_block_id_to_pending_jobs', None)
    if not isinstance(jobs, dict) or not isinstance(index, dict):
        return _PendingWork({}, {}, frozenset(), 'job_index_unavailable')
    key_jobs = {}
    block_jobs = {}
    request_jobs = set()
    checked_types = set()
    for job_id, job in jobs.items():
        if type(job_id) is not int or job_id < 0:
            return _PendingWork({}, {}, frozenset(), 'job_index_unavailable')
        pending_count = getattr(job, 'pending_count', None)
        if type(pending_count) is not int or pending_count <= 0:
            return _PendingWork({}, {}, frozenset(), 'job_index_unavailable')
        job_type = type(job)
        if job_type not in checked_types:
            if not _matches_source(job_type, _JOB_SHA256):
                return _PendingWork({}, {}, frozenset(), 'job_index_source_mismatch')
            checked_types.add(job_type)
        req_id = getattr(job, 'req_id', None)
        keys = getattr(job, 'keys', None)
        if (not isinstance(req_id, str) or not req_id
                or not isinstance(keys, (tuple, list))
                or not all(isinstance(key, bytes) for key in keys)):
            return _PendingWork({}, {}, frozenset(), 'job_index_unavailable')
        fences = []
        for name in ('fenced_block_ids', 'deferred_fence_block_ids'):
            value = getattr(job, name, None)
            if value is None:
                continue
            if (not isinstance(value, (tuple, list))
                    or not all(type(block_id) is int for block_id in value)):
                return _PendingWork({}, {}, frozenset(), 'job_index_unavailable')
            fences.extend(value)
        for key in keys:
            key_jobs.setdefault(key, set()).add(job_id)
        for block_id in fences:
            block_jobs.setdefault(block_id, set()).add(job_id)
        if req_id == request_id:
            request_jobs.add(job_id)
    for block_id, job_ids in index.items():
        if type(block_id) is not int or not isinstance(job_ids, set) or not job_ids:
            return _PendingWork({}, {}, frozenset(), 'block_job_index_unavailable')
        if not all(type(job_id) is int and job_id >= 0 for job_id in job_ids):
            return _PendingWork({}, {}, frozenset(), 'block_job_index_unavailable')
        block_jobs.setdefault(block_id, set()).update(job_ids)
    transfer_jobs = getattr(state, 'transfer_jobs', None)
    if isinstance(transfer_jobs, set):
        if any(job_id not in jobs for job_id in transfer_jobs):
            return _PendingWork({}, {}, frozenset(), 'job_index_unavailable')
        if request_jobs != transfer_jobs:
            return _PendingWork({}, {}, frozenset(), 'job_index_mismatch')
    return _PendingWork(key_jobs, block_jobs, frozenset(request_jobs))


def _batch_work(scheduler, pending):
    """Apply current-batch, drain and reset fences to the job attribution.

    Returns a global reason, or per-key/per-block extras. A stale entry whose
    job already completed is ignored; an unattributable one is conservative.
    """
    reset = getattr(scheduler, '_reset_fence', None)
    loads = getattr(scheduler, '_current_batch_load_jobs', None)
    sync_loads = getattr(scheduler, '_current_batch_sync_loads', None)
    writes = getattr(scheduler, '_current_batch_write_candidate_block_ids', None)
    flushes = getattr(scheduler, '_current_batch_jobs_to_flush', None)
    draining = getattr(scheduler, '_draining_req_ids', None)
    loading = getattr(scheduler, '_chunks_being_loaded', None)
    if (not isinstance(reset, dict) or not isinstance(loads, dict)
            or not isinstance(sync_loads, set) or not isinstance(writes, set)
            or not isinstance(flushes, set) or not isinstance(draining, set)
            or (loading is not None and not isinstance(loading, set))):
        return 'transfer_state_unavailable', None, None
    # Reset-flushed DMA may still land after the job table is cleared.
    if reset:
        return 'reset_fence', None, None
    jobs = scheduler._job_statuses
    for job_id, job in loads.items():
        if type(job_id) is not int:
            return 'load_index_unavailable', None, None
        if job_id not in jobs:
            if not isinstance(getattr(job, 'req_id', None), str):
                return 'load_index_unavailable', None, None
            continue  # completed between steps; the next build clears it
        if getattr(jobs[job_id], 'req_id', None) != getattr(job, 'req_id', None):
            return 'load_index_mismatch', None, None
    for job_id in flushes:
        if type(job_id) is not int:
            return 'flush_index_unavailable', None, None
        # A flush for a completed/removed job leaves no pending transfer.
    if not all(isinstance(req_id, str) for req_id in sync_loads):
        return 'sync_load_index_unavailable', None, None
    if not all(isinstance(req_id, str) for req_id in draining):
        return 'drain_index_unavailable', None, None
    if not all(type(block_id) is int for block_id in writes):
        return 'write_index_unavailable', None, None
    if loading is None:
        loading = frozenset()
    elif not all(isinstance(key, bytes) for key in loading):
        return 'load_key_index_unavailable', None, None
    return None, sync_loads, (writes, loading)


def _observe(native, policy, scheduler, kv_manager, request_id, max_chunks):
    """Collect validated chunks and classify why each one is unconfirmed."""
    pool = getattr(kv_manager, 'block_pool', None)
    evict = getattr(pool, 'evict_blocks', None)
    if not (_matches_source(type(scheduler), _SCHEDULER_SHA256)
            and _matches_source(getattr(native, 'lookup', None), _MANAGER_SHA256)
            and _matches_source(getattr(kv_manager, 'get_block_ids', None), _KV_MANAGER_SHA256)
            and (_matches_source(evict, _POOL_SHA256) or _matches_source(evict, _POOL_OBSERVE_PATCH_SHA256))):
        raise ValueError('native scheduler, cache manager, CPU manager or GPU pool source mismatch')
    if not _matches_source(getattr(policy, 'remove', None), _LRU_SHA256):
        raise ValueError('native CPU LRU source mismatch')
    lookup = getattr(policy, 'get', None)
    if not callable(lookup):
        raise ValueError('native CPU lookup is unavailable')
    scheduler_manager = getattr(scheduler, 'manager', None)
    if scheduler_manager is not native and getattr(scheduler_manager, '_native', None) is not native:
        raise ValueError('CPU manager is not bound to this scheduler')
    if getattr(getattr(scheduler, '_core_block_ids', None), '__self__', None) is not kv_manager:
        raise ValueError('GPU cache manager is not bound to this scheduler')
    states = getattr(scheduler, '_req_status', None)
    blocks = getattr(pool, 'blocks', None)
    unmaterialized = getattr(pool, '_unmaterialized_block_ids', None)
    if not isinstance(states, dict):
        raise ValueError('native scheduler request state is unavailable')
    if not isinstance(blocks, (tuple, list)) or not isinstance(unmaterialized, set):
        raise ValueError('native GPU block state is unavailable')
    enabled = getattr(scheduler, '_offloading_enabled', None)
    if type(enabled) is not bool:
        raise ValueError('native pending transfer state is unavailable')
    if not enabled:
        return CopyObservation((), False, ('offloading_disabled',))
    state = states.get(request_id)
    if state is None:
        return CopyObservation((), False, ('request_state_unavailable',))
    if not _matches_source(type(state), _STATE_SHA256):
        raise ValueError('native request offload state source mismatch')
    config = scheduler.config
    if state.config is not config or state.req.request_id != request_id:
        raise ValueError('request state is not bound to this scheduler')
    pending = _pending_work(scheduler, request_id, state)
    if pending.global_reason is not None:
        return CopyObservation((), False, (pending.global_reason,))
    blocked_reason, sync_loads, batch = _batch_work(scheduler, pending)
    if blocked_reason is not None:
        return CopyObservation((), False, (blocked_reason,))
    if request_id in sync_loads:
        return CopyObservation((), False, ('sync_load_pending',))
    if request_id in scheduler._draining_req_ids:
        return CopyObservation((), False, ('drain_pending',))
    per_chunk = config.blocks_per_chunk
    per_hash = config.tokens_per_hash
    if type(per_chunk) is not int or per_chunk <= 0 or type(per_hash) is not int or per_hash <= 0:
        raise ValueError('unsupported block/hash geometry')
    groups = config.kv_group_configs
    if len(groups) != len(state.group_states):
        raise ValueError('native request group count changed')
    managers = getattr(getattr(kv_manager, 'coordinator', None), 'single_type_managers', None)
    if not isinstance(managers, (tuple, list)):
        raise ValueError('native cache group managers unavailable')
    core_groups = scheduler._core_block_ids(request_id)
    if not isinstance(core_groups, (tuple, list)) or len(core_groups) != len(managers):
        raise ValueError('native request block table unavailable')
    write_candidates, loading_keys = batch
    num_tokens = state.num_offloadable_tokens(state.req.num_computed_tokens)
    chunks = []
    deferred = []
    reasons = set()
    checked_block_types = set()
    checked_chunk_types = set()
    for group, group_state in zip(groups, state.group_states):
        group_id = group.group_idx
        per_block = group.tokens_per_block
        if (type(group_id) is not int or not 0 <= group_id < 2 ** 32
                or type(per_block) is not int or per_block <= 0
                or per_block % per_hash or group.tokens_per_chunk != per_block * per_chunk):
            raise ValueError('unsupported native group geometry')
        if group_id >= len(managers) or getattr(managers[group_id], 'block_pool', None) is not pool:
            # Group IDs are global, and block IDs from another pool can have
            # the same numeric values; they are not GPU-pool observations.
            continue
        # Sliding, recurrent and hybrid state need different semantics.
        if group.sliding_window_size_in_chunks is not None:
            continue
        suffix = group_id.to_bytes(4, 'big')
        limit = state.storable_chunks(group, group_state, num_tokens)
        if type(limit) is not int or limit < 0:
            raise ValueError('invalid native storable chunk count')
        for chunk_index in range(limit):
            if len(chunks) + len(deferred) >= max_chunks:
                return CopyObservation(tuple(chunks), True, tuple(sorted(reasons)), tuple(deferred))
            start = chunk_index * per_chunk
            block_ids = tuple(group_state.block_ids[start:start + per_chunk])
            if len(block_ids) != per_chunk or len(set(block_ids)) != per_chunk:
                continue
            if tuple(core_groups[group_id][start:start + per_chunk]) != block_ids:
                continue
            key = group_state.offload_keys[chunk_index]
            if not isinstance(key, bytes) or len(key) <= 4 or key[-4:] != suffix:
                continue
            hashes = []
            for offset, block_id in enumerate(block_ids):
                if type(block_id) is not int or not 0 < block_id < len(blocks):
                    break
                block = blocks[block_id]
                cls = type(block)
                if cls not in checked_block_types:
                    if not _matches_source(cls, _BLOCK_SHA256):
                        raise ValueError('GPU block metadata source mismatch')
                    checked_block_types.add(cls)
                boundary = (start + offset + 1) * per_block
                hash_index = boundary // per_hash - 1
                if hash_index >= len(state.req.block_hashes):
                    break
                expected = state.req.block_hashes[hash_index] + suffix
                if (block.block_id != block_id or block.is_null or block_id in unmaterialized
                        or block.block_hash != expected or block.block_hash_num_tokens != boundary):
                    break
                hashes.append(expected)
            # The CPU key covers the whole chunk. A single block hash is never
            # allowed to stand in for a multi-block chunk.
            if len(hashes) != per_chunk or hashes[-1] != key:
                continue
            copy = ChunkCopy(group_id, chunk_index, block_ids, key, tuple(hashes))
            blocking = None
            if key in pending.key_jobs:
                blocking = 'chunk_transfer_pending'
            elif any(block_id in pending.block_jobs for block_id in block_ids):
                blocking = 'block_transfer_pending'
            elif any(block_id in write_candidates for block_id in block_ids):
                blocking = 'block_write_pending'
            elif key in loading_keys:
                blocking = 'chunk_load_pending'
            if blocking is not None:
                reasons.add(blocking)
                deferred.append(copy)
                continue
            chunk = lookup(key)
            if chunk is None:
                continue
            cls = type(chunk)
            if cls not in checked_chunk_types:
                if not _matches_source(cls, _CHUNK_SHA256):
                    raise ValueError('CPU chunk metadata source mismatch')
                checked_chunk_types.add(cls)
            if chunk.invalidated:
                reasons.add('cpu_chunk_invalidated')
                continue
            if not chunk.is_ready:
                reasons.add('cpu_chunk_not_ready')
                if pending.request_jobs or key in loading_keys or any(
                        block_id in write_candidates for block_id in block_ids):
                    deferred.append(copy)
                continue
            if chunk.ref_cnt != 0:
                reasons.add('cpu_chunk_shared')
                deferred.append(copy)
                continue
            chunks.append(copy)
    return CopyObservation(tuple(chunks), False, tuple(sorted(reasons)), tuple(deferred))


def observe_complete_copies(scheduler, native, kv_manager, request_id, *, max_chunks=MAX_CHUNKS):
    """Observe matching complete CPU chunks for one current native request.

    Uses the scheduler's group-specific logical block IDs and offload keys;
    never maps a multi-block CPU chunk from a single GPU block hash. Restricts
    observations to full-attention groups, completely computed chunks and
    matching full-block primary hashes. Null, partial, recycled, unhashed,
    unmaterialized, CPU-pending, invalidated and busy chunks are excluded.

    Pending load/store work is attributed per request, offload key and fenced
    block using the pinned scheduler's job records and block index. An
    unrelated job does not suppress an otherwise complete chunk. Unattributable
    state still fails closed with an explicit reason. Fully validated chunks
    withheld by pending work are returned in ``deferred`` for a later bounded
    read-only CPU check; the original GPU block table may be released first, so
    a late confirmation never reasserts GPU alias stability.
    """
    if not isinstance(request_id, str) or not request_id:
        raise ValueError('request_id must be a nonempty string')
    if type(max_chunks) is not int or not 0 <= max_chunks <= MAX_CHUNKS:
        raise ValueError('invalid observation capacity')
    policy = getattr(native, '_policy', None)
    return _observe(native, policy, scheduler, kv_manager, request_id, max_chunks)


def observe_late_copies(native, scheduler, request_id, candidates):
    """Re-check CPU state for chunks validated before request finish.

    Caller holds the native manager lock. GPU blocks are deliberately not read:
    the core scheduler may already have released and reused those IDs. The
    candidate keys and block hashes were fully correlated under the lock at
    finish; this pass only asks whether the corresponding CPU chunk is now
    present, ready, unshared and not invalidated. It is still observation only
    and never authorizes eviction.
    """
    if not isinstance(request_id, str) or not request_id:
        raise ValueError('request_id must be a nonempty string')
    if not isinstance(candidates, (tuple, list)) or not candidates:
        raise ValueError('candidate chunks are required')
    for copy in candidates:
        if not isinstance(copy, ChunkCopy):
            raise ValueError('invalid candidate chunk')
    policy = getattr(native, '_policy', None)
    lookup = getattr(policy, 'get', None)
    if not callable(lookup) or not _matches_source(getattr(policy, 'remove', None), _LRU_SHA256):
        raise ValueError('native CPU LRU source mismatch')
    jobs = getattr(scheduler, '_job_statuses', None)
    index = getattr(scheduler, '_block_id_to_pending_jobs', None)
    reset = getattr(scheduler, '_reset_fence', None)
    writes = getattr(scheduler, '_current_batch_write_candidate_block_ids', None)
    loading = getattr(scheduler, '_chunks_being_loaded', None)
    if (not isinstance(jobs, dict) or not isinstance(index, dict)
            or not isinstance(reset, dict) or not isinstance(writes, set)
            or (loading is not None and not isinstance(loading, set))):
        raise ValueError('native transfer state is unavailable')
    if loading is None:
        loading = frozenset()
    if reset:
        return (), (), 'reset_fence'
    key_jobs = {}
    block_jobs = {}
    for block_id, job_ids in index.items():
        if type(block_id) is not int or not isinstance(job_ids, set) or not job_ids:
            return (), tuple(candidates), 'block_job_index_unavailable'
        block_jobs.setdefault(block_id, set()).update(job_ids)
    for job_id, job in jobs.items():
        pending_count = getattr(job, 'pending_count', None)
        keys = getattr(job, 'keys', None)
        if (type(job_id) is not int or type(pending_count) is not int or pending_count <= 0
                or not isinstance(keys, (tuple, list))
                or not all(isinstance(key, bytes) for key in keys)):
            return (), tuple(candidates), 'job_index_unavailable'
        fences = []
        for name in ('fenced_block_ids', 'deferred_fence_block_ids'):
            value = getattr(job, name, None)
            if value is None:
                continue
            if (not isinstance(value, (tuple, list))
                    or not all(type(block_id) is int for block_id in value)):
                return (), tuple(candidates), 'job_index_unavailable'
            fences.extend(value)
        for key in keys:
            key_jobs.setdefault(key, set()).add(job_id)
        for block_id in fences:
            block_jobs.setdefault(block_id, set()).add(job_id)
    checked_chunk_types = set()
    confirmed = []
    remaining = []
    for copy in candidates:
        if (copy.cpu_key in key_jobs or any(block_id in block_jobs for block_id in copy.block_ids)
                or copy.cpu_key in loading
                or any(block_id in writes for block_id in copy.block_ids)):
            remaining.append(copy)
            continue
        chunk = lookup(copy.cpu_key)
        if chunk is None:
            continue
        cls = type(chunk)
        if cls not in checked_chunk_types:
            if not _matches_source(cls, _CHUNK_SHA256):
                raise ValueError('CPU chunk metadata source mismatch')
            checked_chunk_types.add(cls)
        if chunk.invalidated:
            continue
        if not chunk.is_ready:
            continue
        if chunk.ref_cnt != 0:
            remaining.append(copy)
            continue
        confirmed.append(copy)
    return tuple(confirmed), tuple(remaining), None

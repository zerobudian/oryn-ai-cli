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
    # A lock-scoped observation is never itself an authorization to evict.
    eviction_authorized: bool = False


def observe_complete_copies(scheduler, native, kv_manager, request_id, *, max_chunks=MAX_CHUNKS):
    """Observe matching complete CPU chunks for one current native request.

    Uses the scheduler's group-specific logical block IDs and offload keys;
    never maps a multi-block CPU chunk from a single GPU block hash. Restricts
    observations to full-attention groups, completely computed chunks and
    matching full-block primary hashes. Null, partial, recycled, unhashed,
    unmaterialized, CPU-pending, invalidated and busy chunks are excluded.
    Any pending scheduler job suppresses *all* results, because the native
    block-to-job fence is not a complete load/store index. Unknown group or
    native layout raises rather than making a coverage claim.
    """
    if not isinstance(request_id, str) or not request_id:
        raise ValueError('request_id must be a nonempty string')
    if type(max_chunks) is not int or not 0 <= max_chunks <= MAX_CHUNKS:
        raise ValueError('invalid observation capacity')
    pool = getattr(kv_manager, 'block_pool', None)
    evict = getattr(pool, 'evict_blocks', None)
    if not (_matches_source(type(scheduler), _SCHEDULER_SHA256)
            and _matches_source(getattr(native, 'lookup', None), _MANAGER_SHA256)
            and _matches_source(getattr(kv_manager, 'get_block_ids', None), _KV_MANAGER_SHA256)
            and (_matches_source(evict, _POOL_SHA256) or _matches_source(evict, _POOL_OBSERVE_PATCH_SHA256))):
        raise ValueError('native scheduler, cache manager, CPU manager or GPU pool source mismatch')
    policy = getattr(native, '_policy', None)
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
    jobs = getattr(scheduler, '_job_statuses', None)
    blocks = getattr(pool, 'blocks', None)
    unmaterialized = getattr(pool, '_unmaterialized_block_ids', None)
    if not isinstance(states, dict) or not isinstance(jobs, dict):
        raise ValueError('native scheduler request or job state is unavailable')
    if not isinstance(blocks, (tuple, list)) or not isinstance(unmaterialized, set):
        raise ValueError('native GPU block state is unavailable')
    # Reset-flushed jobs can still DMA after _job_statuses is cleared. A new
    # step can also have writes or flushes not yet reflected in that map.
    pending_fields = ('_reset_fence', '_current_batch_load_jobs', '_current_batch_jobs_to_flush',
                      '_current_batch_write_candidate_block_ids', '_current_batch_sync_loads',
                      '_draining_req_ids')
    pending = [getattr(scheduler, name, None) for name in pending_fields]
    enabled = getattr(scheduler, '_offloading_enabled', None)
    if any(value is None for value in pending) or type(enabled) is not bool:
        raise ValueError('native pending transfer state is unavailable')
    if not hasattr(scheduler, '_chunks_being_loaded'):
        raise ValueError('native in-flight load state is unavailable')
    if jobs or any(pending) or scheduler._chunks_being_loaded or not enabled:
        return CopyObservation((), False)
    state = states.get(request_id)
    if state is None:
        return CopyObservation((), False)
    if not _matches_source(type(state), _STATE_SHA256):
        raise ValueError('native request offload state source mismatch')
    config = scheduler.config
    if state.config is not config or state.req.request_id != request_id:
        raise ValueError('request state is not bound to this scheduler')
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
    num_tokens = state.num_offloadable_tokens(state.req.num_computed_tokens)
    copies = []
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
            if len(copies) >= max_chunks:
                return CopyObservation(tuple(copies), True)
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
            if len(hashes) != per_chunk or hashes[-1] != key:
                continue
            chunk = lookup(key)
            if chunk is None:
                continue
            cls = type(chunk)
            if cls not in checked_chunk_types:
                if not _matches_source(cls, _CHUNK_SHA256):
                    raise ValueError('CPU chunk metadata source mismatch')
                checked_chunk_types.add(cls)
            if not chunk.is_ready or chunk.invalidated or chunk.ref_cnt != 0:
                continue
            copies.append(ChunkCopy(group_id, chunk_index, block_ids, key, tuple(hashes)))
    return CopyObservation(tuple(copies), False)

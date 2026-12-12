"""Observe native GPU prefix blocks at request completion, without mutation.

Capture is advisory: it does not prove exclusive ownership or that an
offloaded CPU copy exists, and cannot be used to enable eviction by itself.
The caller runs on the scheduler thread while the offload manager lock is held.
"""
from .session_kv import BlockClaim
from .session_kv_cpu import _matches_source
from .session_kv_gpu import _BLOCK_SHA256, _POOL_OBSERVE_PATCH_SHA256, _POOL_SHA256

MAX_CLAIMS = 32768
MAX_ALIASES_PER_BLOCK = 8


def capture_finished_blocks(kv_manager, block_groups, skip_groups, generation, max_claims=MAX_CLAIMS):
    """Capture supported GPU groups, excluding recurrent and host pools.

    Native block IDs are pool-local. The group's pool must be the main GPU
    pool, and aliases must be captured before the caller frees the request.
    Unknown, unmaterialized, null and unhashed blocks are ignored. The source
    gates make a changed upstream layout fail closed.
    """
    if type(max_claims) is not int or not 0 <= max_claims <= MAX_CLAIMS:
        raise ValueError('invalid snapshot capacity')
    if max_claims == 0:
        return ()
    pool = getattr(kv_manager, 'block_pool', None)
    evict = getattr(pool, 'evict_blocks', None)
    if pool is None or not (_matches_source(evict, _POOL_SHA256)
                            or _matches_source(evict, _POOL_OBSERVE_PATCH_SHA256)):
        raise ValueError('GPU block pool source does not match the pinned contract')
    groups = getattr(getattr(kv_manager, 'coordinator', None), 'single_type_managers', None)
    aliases_by_id = getattr(pool, 'cached_block_hashes_by_block', None)
    unmaterialized = getattr(pool, '_unmaterialized_block_ids', None)
    blocks = getattr(pool, 'blocks', None)
    if (not isinstance(groups, (tuple, list)) or not isinstance(aliases_by_id, dict)
            or not isinstance(unmaterialized, set) or not isinstance(blocks, (tuple, list))):
        raise ValueError('GPU block pool or group metadata is unavailable')
    if len(groups) != len(block_groups):
        raise ValueError('native group count changed')
    skip = frozenset(skip_groups)
    claims = {}
    verified_types = set()
    for group_id, ids in enumerate(block_groups):
        if group_id in skip or getattr(groups[group_id], 'block_pool', None) is not pool:
            continue
        for block_id in ids:
            if type(block_id) is not int or not 0 <= block_id < len(blocks):
                raise ValueError('invalid native GPU block id')
            block = blocks[block_id]
            cls = type(block)
            if cls not in verified_types:
                if not _matches_source(cls, _BLOCK_SHA256):
                    raise ValueError('GPU block metadata source does not match the pinned contract')
                verified_types.add(cls)
            if (block.block_id != block_id or block.is_null or block.block_hash is None
                    or block_id in unmaterialized):
                continue
            secondary = aliases_by_id.get(block_id, ())
            if len(secondary) > MAX_ALIASES_PER_BLOCK:
                continue
            aliases = set(secondary)
            aliases.add(block.block_hash)
            if len(aliases) > MAX_ALIASES_PER_BLOCK:
                continue
            claims[block_id] = BlockClaim(block_id, generation, frozenset(aliases))
            if len(claims) >= max_claims:
                return tuple(claims.values())
    return tuple(claims.values())

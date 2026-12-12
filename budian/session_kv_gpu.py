"""Hash-bound GPU prefix invalidation primitive; not wired into serving.

The caller must execute at the engine scheduler's safe point and supply both a
snapshot of every block alias and a predicate covering exclusive ownership,
completed CPU copies, and all in-flight transfers.
This does not establish session ownership or schedule idle sweeps.
"""
from .session_kv_cpu import _matches_source


_POOL_SHA256 = 'af268a97ef2420926dc5373ffb1c27385aed9b023028ae37e9ec489c1c7b5dce'
_POOL_OBSERVE_PATCH_SHA256 = '5add45313c925f3f7c38d9d64e1de55d21f1446d32879472ff3688410f37761d'
_BLOCK_SHA256 = 'ffac984988ac0d2d250d4536c01bf4344c193130ad702ff2c0f34fde4907a88d'


def gpu_reclaimer(pool, can_evict):
    """Build a fail-closed invalidator for a pinned vLLM BlockPool.

    Input maps block IDs to their complete primary/secondary hash snapshots.
    A reused ID, changed alias set, active/null/unmaterialized block, or a
    negative ownership/transfer check aborts the whole batch before mutation.
    Successful invalidation removes prefix hashes; the preallocated GPU pool
    itself does not shrink. Raw hashes must stay in memory and out of logs.
    The predicate must only read state that remains stable at the safe point.
    """
    evict = getattr(pool, 'evict_blocks', None)
    if not callable(can_evict):
        raise ValueError('ownership, CPU copy and in-flight transfer predicate is required')
    if not callable(evict) or not (_matches_source(evict, _POOL_SHA256)
                                   or _matches_source(evict, _POOL_OBSERVE_PATCH_SHA256)):
        raise ValueError('GPU block pool source does not match the pinned contract')
    if not isinstance(getattr(pool, 'cached_block_hashes_by_block', None), dict):
        raise ValueError('GPU block alias index is unavailable')
    if not isinstance(getattr(pool, '_unmaterialized_block_ids', None), set):
        raise ValueError('GPU materialization state is unavailable')

    verified_block_types = set()

    def drop(claims):
        if not isinstance(claims, dict):
            raise ValueError('block claims must map IDs to complete alias snapshots')
        for block_id, expected in claims.items():
            if type(block_id) is not int or not 0 <= block_id < len(pool.blocks):
                raise ValueError('invalid GPU block ID')
            if not isinstance(expected, frozenset) or not expected:
                raise ValueError('a nonempty immutable alias snapshot is required')
            block = pool.blocks[block_id]
            block_type = type(block)
            if block_type not in verified_block_types:
                if not _matches_source(block_type, _BLOCK_SHA256):
                    raise ValueError('GPU block metadata source does not match the pinned contract')
                verified_block_types.add(block_type)
            primary = block.block_hash
            actual = set(pool.cached_block_hashes_by_block.get(block_id, ()))
            if primary is not None:
                actual.add(primary)
            if (block.block_id != block_id or primary is None or block.is_null or block.ref_cnt != 0
                    or block_id in pool._unmaterialized_block_ids
                    or actual != expected or can_evict(block_id, expected) is not True):
                raise RuntimeError('GPU cache block changed, is busy, or is not safe to evict')
        evict(set(claims))
        for block_id in claims:
            if (pool.blocks[block_id].block_hash is not None
                    or pool.cached_block_hashes_by_block.get(block_id)):
                raise RuntimeError('native GPU invalidation did not remove all aliases')

    return drop

"""Hash-bound CPU KV invalidation primitive; not wired into serving.

Calls must run while the native offloading manager's lock is already held.
This primitive cannot establish session ownership: its caller must supply an
exclusive-ownership predicate. It does not implement GPU block reclamation,
idle sweeps, or enable session KV enforcement.
"""
import hashlib
import inspect
from pathlib import Path


_MANAGER_SHA256 = 'f150f55389900277693da062055e8ef70bb1381840bfd5978bf5f5e28b21f49d'
_LRU_SHA256 = 'c2681eaf19338fd4859abb4a563a7cfd866cc73c9fdd00c743487ee1df32c536'
_CHUNK_SHA256 = '293e2f97766d0a244622b45dcfff3ff75c5b269d52cb40cf7c42cbc5b9c17521'


def _matches_source(function, expected):
    try:
        filename = inspect.getsourcefile(function)
        return bool(filename) and hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected
    except (OSError, TypeError):
        return False


def cpu_reclaimer(native, is_exclusive):
    """Build a fail-closed per-key CPU invalidator for the pinned native LRU.

    Ownership and chunk state are checked together under the *caller's* native
    manager lock before any mutation. Busy, pending-write, leased, already
    invalidated or non-exclusive chunks leave the whole batch untouched and
    raise for retry. Missing chunks are already gone. A successful return
    means every requested key is absent, not that RSS was returned to the OS.
    The ownership predicate must only read state protected by the same lock.
    """
    invalidate = getattr(native, '_invalidate', None)
    policy = getattr(native, '_policy', None)
    lookup = getattr(policy, 'get', None)
    remove = getattr(policy, 'remove', None)
    if not callable(is_exclusive):
        raise ValueError('exclusive ownership predicate is required')
    if not (callable(invalidate) and callable(lookup) and callable(remove)
            and _matches_source(invalidate, _MANAGER_SHA256)
            and _matches_source(remove, _LRU_SHA256)):
        raise ValueError('native CPU manager or LRU source does not match the pinned contract')

    verified_chunk_types = set()

    def drop(keys):
        keys = tuple(dict.fromkeys(keys))
        for key in keys:
            chunk = lookup(key)
            if chunk is None:
                continue
            chunk_type = type(chunk)
            if chunk_type not in verified_chunk_types:
                if not _matches_source(chunk_type, _CHUNK_SHA256):
                    raise ValueError('CPU chunk state source does not match the pinned contract')
                verified_chunk_types.add(chunk_type)
            if (is_exclusive(key) is not True or chunk.ref_cnt != 0 or not chunk.is_ready
                    or chunk.retained or chunk.invalidated):
                raise RuntimeError('CPU cache chunk is busy, retained or not exclusively owned')
        invalidate(keys)
        if any(lookup(key) is not None for key in keys):
            raise RuntimeError('native CPU invalidation did not release all requested keys')

    return drop

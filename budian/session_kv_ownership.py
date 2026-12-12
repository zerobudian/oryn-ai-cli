"""Conservative, bounded per-generation GPU block ownership accounting.

This engine-independent component is not wired to eviction. A complete answer
requires an authoritative source of *every* allocation, hit, preemption,
release, reuse and reset, including anonymous requests. The current observer
does not provide that coverage and must create this index incomplete.

Inputs are opaque 32-byte request/session digests and in-memory native hash
aliases. Neither identifiers nor hashes are emitted to logs or persisted.
The caller serializes all events at the native scheduler safe point.
"""
from dataclasses import dataclass, field


@dataclass(slots=True, repr=False)
class _Block:
    aliases: frozenset
    owners: set = field(default_factory=set)
    active: set = field(default_factory=set)


class OwnershipIndex:
    """Track observed block users; incomplete observations never prove exclusivity."""

    def __init__(self, *, complete_from_empty_pool=False, max_blocks=32768,
                 max_requests=4096, max_owners=32, max_aliases=8, max_references=131072):
        if type(complete_from_empty_pool) is not bool:
            raise ValueError('completeness flag must be boolean')
        for value in (max_blocks, max_requests, max_owners, max_aliases, max_references):
            if type(value) is not int or value <= 0:
                raise ValueError('limits must be positive integers')
        # True requires an independently verified empty native pool and
        # uninterrupted, authoritative observation from that point onward.
        self._complete = complete_from_empty_pool
        self._max_blocks = max_blocks
        self._max_requests = max_requests
        self._max_owners = max_owners
        self._max_aliases = max_aliases
        self._max_references = max_references
        self._references = 0
        self._requests = {}
        self._request_blocks = {}
        self._blocks = {}

    @staticmethod
    def _digest(value):
        if not isinstance(value, bytes) or len(value) != 32:
            raise ValueError('opaque identifier must be a 32-byte digest')
        return value

    def _lose(self, message):
        self._complete = False
        raise ValueError(message)

    def mark_incomplete(self):
        """Lose authority permanently for this generation, without dropping observations."""
        self._complete = False

    def reset(self):
        """Drop all observations after a native reset; authority never returns."""
        self._complete = False
        self._references = 0
        self._requests.clear()
        self._request_blocks.clear()
        self._blocks.clear()

    def begin(self, request_digest, session_digest=None):
        """Begin an identified or anonymous request; repeated begin is idempotent."""
        try:
            request_digest = self._digest(request_digest)
            if session_digest is not None:
                session_digest = self._digest(session_digest)
        except ValueError:
            self._lose('invalid opaque ownership identifier')
        if request_digest in self._requests:
            if self._requests[request_digest] != session_digest:
                self._lose('request identity changed within a generation')
            return
        if len(self._requests) >= self._max_requests:
            self._lose('request ownership capacity exceeded')
        self._requests[request_digest] = session_digest
        self._request_blocks[request_digest] = set()

    def observe(self, request_digest, block_id, aliases):
        """Record allocation or prefix hit for an active request.

        Empty aliases represent an allocated block not yet materialized; they
        can never establish exclusivity. A subsequent materialization may add
        aliases, but a changed nonempty snapshot requires an explicit reuse
        event so an unobserved lifecycle cannot be mistaken for ownership.
        """
        if request_digest not in self._requests:
            self._lose('block observed without request identity')
        if type(block_id) is not int or block_id < 0:
            self._lose('invalid block id')
        if not isinstance(aliases, frozenset) or any(not isinstance(key, bytes) or not key for key in aliases):
            self._lose('aliases must be immutable nonempty byte values')
        if len(aliases) > self._max_aliases:
            self._lose('block alias capacity exceeded')
        block = self._blocks.get(block_id)
        if block is None:
            if len(self._blocks) >= self._max_blocks:
                self._lose('block ownership capacity exceeded')
            block = self._blocks[block_id] = _Block(aliases)
        elif block.aliases and aliases != block.aliases:
            self._lose('block aliases changed without an authoritative reuse event')
        elif not block.aliases:
            block.aliases = aliases
        owner = self._requests[request_digest]
        if owner not in block.owners and len(block.owners) >= self._max_owners:
            self._lose('block owner capacity exceeded')
        if request_digest not in block.active and self._references >= self._max_references:
            self._lose('active reference capacity exceeded')
        block.owners.add(owner)  # None is a conservative anonymous owner.
        if request_digest not in block.active:
            block.active.add(request_digest)
            self._request_blocks[request_digest].add(block_id)
            self._references += 1

    def release(self, request_digest, *, preempted=False):
        """Release active references after finish or preemption, retaining ownership."""
        if type(preempted) is not bool:
            self._lose('preemption flag must be boolean')
        if request_digest not in self._requests:
            self._lose('release observed without request identity')
        del self._requests[request_digest]
        for block_id in self._request_blocks.pop(request_digest):
            self._blocks[block_id].active.remove(request_digest)
            self._references -= 1

    def reuse(self, block_id):
        """Forget prior owners only when native pool reports actual reuse."""
        if type(block_id) is not int or block_id < 0:
            self._lose('invalid block id')
        block = self._blocks.get(block_id)
        if block is not None and block.active:
            self._lose('active block reported reused')
        self._blocks.pop(block_id, None)

    def aliases_changed(self, block_id, aliases):
        """Refresh a tracked physical block's aliases after a native mutation.

        Hash moves can introduce owners we did not observe. Updating a known
        block therefore never upgrades an incomplete index to authoritative.
        """
        if type(block_id) is not int or block_id < 0:
            self._lose('invalid block id')
        if not isinstance(aliases, frozenset) or any(not isinstance(key, bytes) or not key for key in aliases):
            self._lose('aliases must be immutable nonempty byte values')
        if len(aliases) > self._max_aliases:
            self._lose('block alias capacity exceeded')
        block = self._blocks.get(block_id)
        if block is None:
            # A hash appeared for a block whose owner we never observed.
            self._complete = False
            return
        # Even an observed transition cannot establish the ownership of
        # hash copies or moves without the scheduler's complete history.
        if block.aliases != aliases:
            self._complete = False
        block.aliases = aliases

    def exclusively_idle(self, block_id, aliases, session_digest):
        """True only for a complete generation, matching aliases and sole idle owner."""
        if not self._complete or not isinstance(session_digest, bytes) or len(session_digest) != 32:
            return False
        block = self._blocks.get(block_id)
        return bool(block is not None and block.aliases and block.aliases == aliases
                    and not block.active and block.owners == {session_digest})

    def stats(self):
        """Only aggregate counts leave the index."""
        return {'complete': self._complete, 'blocks': len(self._blocks),
                'active_requests': len(self._requests)}

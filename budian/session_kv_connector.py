"""Opt-in observing connector for the pinned vLLM offload protocol.

The native connector and scheduler own all execution and transfers. This
subclass adds only a scheduler-thread snapshot before request blocks are freed;
it performs no eviction and is not a complete session-retention implementation.
"""
import hashlib
import hmac
import logging
import secrets

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector

from .session_kv_manager import SessionAwareManager
from .session_kv_ownership import OwnershipIndex

logger = logging.getLogger(__name__)


class SessionKVObservingConnector(OffloadingConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        # This hook is intentionally incomplete: preemption, reuse and some
        # prefix-hit paths bypass the connector. No ownership verdict from it
        # can enable eviction until authoritative hooks cover every event.
        self._ownership = OwnershipIndex()
        self._ownership_key = secrets.token_bytes(32)
        self._ownership_enabled = self.connector_scheduler is not None
        # A request released by the native finish hook may still receive the
        # patched scheduler's "finished" event for the same request. Remember
        # the digest so a duplicate release is a no-op rather than an apparent
        # coverage gap. This is insertion-ordered so an engine running without
        # the scheduler patch cannot grow it without bound.
        self._oryn_released = {}
        self._oryn_released_limit = 4096
        self._oryn_closed = False
        self._cpu_copy_observation_failed = False

    def oryn_idle_timeout(self):
        """Optional patched-engine deadline; never starts an eviction."""
        if self._oryn_closed:
            return None
        manager = getattr(self.connector_scheduler, 'manager', None)
        if not isinstance(manager, SessionAwareManager) or manager.mode != 'observe':
            return None
        with manager.lock:
            return manager.observe_idle_timeout()

    def oryn_on_idle_timeout(self):
        """Run read-only observation on the engine thread under manager lock."""
        if self._oryn_closed:
            return True
        manager = getattr(self.connector_scheduler, 'manager', None)
        if not isinstance(manager, SessionAwareManager) or manager.mode != 'observe':
            return True
        with manager.lock:
            return manager.observe_idle_due()

    def shutdown(self):
        self._oryn_closed = True
        self._ownership_enabled = False
        manager = getattr(self, '_kv_cache_manager', None)
        pool = getattr(manager, 'block_pool', None)
        setter = getattr(pool, 'oryn_set_ownership_observer', None)
        if callable(setter):
            try:
                setter(None)
            except Exception:
                logger.warning('session KV pool observer shutdown unavailable; native shutdown continues')
        return super().shutdown()

    def _opaque(self, kind, value):
        return hmac.new(self._ownership_key, kind + value.encode('utf-8'), hashlib.sha256).digest()

    def _owner_digest(self, request):
        """Return the keyed session digest, or None for an anonymous request."""
        params = getattr(request, 'kv_transfer_params', None)
        value = params.get('_oryn_session') if isinstance(params, dict) else None
        return self._opaque(b'session\0', value) if isinstance(value, str) and value.strip() else None

    def _reset_ownership(self):
        """Drop all observations and start a fresh, still-incomplete generation."""
        self._ownership = OwnershipIndex()
        self._ownership_key = secrets.token_bytes(32)
        self._oryn_released.clear()
        self._ownership_enabled = (self.connector_scheduler is not None
                                   and not getattr(self, '_oryn_closed', False))

    def _observe_allocation(self, request, groups):
        if not self._ownership_enabled:
            return
        try:
            request_digest = self._opaque(b'request\0', request.request_id)
            owner = self._owner_digest(request)
            self._ownership.begin(request_digest, owner)
            self._oryn_released.pop(request_digest, None)
            kv_manager = self._kv_cache_manager
            pool = kv_manager.block_pool
            managers = kv_manager.coordinator.single_type_managers
            if len(groups) != len(managers):
                raise ValueError('native group count changed')
            for group_id, group in enumerate(groups):
                if managers[group_id].block_pool is not pool:
                    continue
                for block in group:
                    if block.is_null:
                        continue
                    secondary = pool.cached_block_hashes_by_block.get(block.block_id, ())
                    if len(secondary) > 8:
                        raise ValueError('block alias capacity exceeded')
                    aliases = set(secondary)
                    if block.block_hash is not None:
                        aliases.add(block.block_hash)
                    self._ownership.observe(request_digest, block.block_id, frozenset(aliases))
        except Exception:
            # Observation is best effort. Losing any event makes all future
            # exclusive verdicts false and must never interrupt the engine.
            self._ownership.mark_incomplete()
            self._ownership_enabled = False
            logger.warning('session KV ownership observation unavailable; native offloading continues')

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        result = super().update_state_after_alloc(request, blocks, num_external_tokens)
        # Runs on the scheduler thread; no extra acquisition of manager.lock,
        # which the native connector may already hold for the whole step.
        self._observe_allocation(request, blocks.blocks)
        return result

    def oryn_ownership_event(self, request, blocks, event):
        """Consume an optional scheduler patch's non-authoritative event.

        The observer is never complete by default: block reuse still depends
        on a separate native pool hook. These events must not enable eviction.
        """
        if not self._ownership_enabled:
            return
        try:
            if event == 'reset':
                self._reset_ownership()
                return
            if event not in ('started', 'allocated', 'hit', 'preempted', 'finished'):
                raise ValueError('unknown ownership event')
            request_digest = self._opaque(b'request\0', request.request_id)
            if event in ('allocated', 'hit'):
                self._observe_allocation(request, blocks.blocks)
            elif event == 'started':
                self._ownership.begin(request_digest, self._owner_digest(request))
                self._oryn_released.pop(request_digest, None)
            elif event == 'preempted':
                self._ownership.release(request_digest, preempted=True)
                self._oryn_released.pop(request_digest, None)
            elif request_digest in self._oryn_released:
                self._oryn_released.pop(request_digest, None)
            else:
                self._ownership.release(request_digest)
        except Exception:
            self.oryn_ownership_incomplete()

    def oryn_ownership_incomplete(self):
        """Fail closed if a scheduler snapshot or hook invocation failed."""
        self._ownership.mark_incomplete()
        self._ownership_enabled = False

    def bind_kv_cache_manager(self, kv_cache_manager):
        result = super().bind_kv_cache_manager(kv_cache_manager)
        setter = getattr(kv_cache_manager.block_pool, 'oryn_set_ownership_observer', None)
        if self._ownership_enabled and callable(setter):
            try:
                setter(self._oryn_pool_event)
            except Exception:
                self.oryn_ownership_incomplete()
        return result

    def _oryn_pool_event(self, event, block):
        """Consume block-pool events only on the scheduler thread."""
        if not self._ownership_enabled:
            return
        try:
            if event == 'reset':
                self._reset_ownership()
            elif event == 'reuse':
                self._ownership.reuse(block.block_id)
            elif event == 'aliases':
                pool = self._kv_cache_manager.block_pool
                secondary = pool.cached_block_hashes_by_block.get(block.block_id, ())
                if len(secondary) > 8:
                    raise ValueError('block alias capacity exceeded')
                aliases = set(secondary)
                if block.block_hash is not None:
                    aliases.add(block.block_hash)
                self._ownership.aliases_changed(block.block_id, frozenset(aliases))
            else:
                raise ValueError('unknown native pool event')
        except Exception:
            self.oryn_ownership_incomplete()

    def reset_cache(self):
        try:
            return super().reset_cache()
        finally:
            # A failed reset leaves its precise effects uncertain. Drop every
            # prior observation and begin a fresh *incomplete* generation.
            self._reset_ownership()

    def request_finished_all_groups(self, request, block_ids):
        result = super().request_finished_all_groups(request, block_ids)
        scheduler = self.connector_scheduler
        manager = getattr(scheduler, 'manager', None)
        kv_manager = self._kv_cache_manager
        if self._ownership_enabled and kv_manager is not None:
            try:
                managers = kv_manager.coordinator.single_type_managers
                if len(managers) != len(block_ids):
                    raise ValueError('native group count changed')
                groups = tuple(tuple(managers[i].block_pool.blocks[block_id] for block_id in ids)
                               for i, ids in enumerate(block_ids))
                self._observe_allocation(request, groups)
            except Exception:
                self._ownership.mark_incomplete()
                self._ownership_enabled = False
                logger.warning('session KV ownership observation unavailable; native offloading continues')
        if isinstance(manager, SessionAwareManager) and kv_manager is not None:
            try:
                # super() has completed any short manager-locked region. The
                # core scheduler has not freed the blocks until we return.
                with manager.lock:
                    manager.observe_finished_blocks(request.request_id, kv_manager, block_ids)
            except Exception:
                # Do not log hashes, request identifiers or exception details.
                logger.warning('session KV block observation unavailable; native offloading continues')
            try:
                # Same scheduler thread, before core frees its block table.
                # The native manager lock protects the CPU chunk state and
                # scheduler transfer snapshot throughout the observation.
                with manager.lock:
                    manager.observe_finished_cpu_copies(request.request_id, scheduler, kv_manager)
                self._cpu_copy_observation_failed = False
            except Exception:
                if not self._cpu_copy_observation_failed:
                    logger.warning('session KV CPU copy observation unavailable; native offloading continues')
                    self._cpu_copy_observation_failed = True
        if self._ownership_enabled:
            try:
                digest = self._opaque(b'request\0', request.request_id)
                self._ownership.release(digest)
                self._oryn_released[digest] = None
                while len(self._oryn_released) > self._oryn_released_limit:
                    self._oryn_released.pop(next(iter(self._oryn_released)))
            except ValueError:
                self._ownership.mark_incomplete()
        return result

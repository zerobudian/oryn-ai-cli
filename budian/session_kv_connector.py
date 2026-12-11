"""Opt-in observing connector for the pinned vLLM offload protocol.

The native connector and scheduler own all execution and transfers. This
subclass adds only a scheduler-thread snapshot before request blocks are freed;
it performs no eviction and is not a complete session-retention implementation.
"""
import logging

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector

from .session_kv_manager import SessionAwareManager

logger = logging.getLogger(__name__)


class SessionKVObservingConnector(OffloadingConnector):
    def request_finished_all_groups(self, request, block_ids):
        result = super().request_finished_all_groups(request, block_ids)
        scheduler = self.connector_scheduler
        manager = getattr(scheduler, 'manager', None)
        kv_manager = self._kv_cache_manager
        if isinstance(manager, SessionAwareManager) and kv_manager is not None:
            try:
                # super() has completed any short manager-locked region. The
                # core scheduler has not freed the blocks until we return.
                with manager.lock:
                    manager.observe_finished_blocks(request.request_id, kv_manager, block_ids)
            except Exception:
                # Do not log hashes, request identifiers or exception details.
                logger.warning('session KV block observation unavailable; native offloading continues')
        return result

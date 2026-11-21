"""Out-of-tree vLLM OffloadingSpec adding per-session KV lifecycle tracking.

This module imports vLLM, so it is only loaded inside the engine process. The
CPU audit cannot import it; ``session_kv_factory`` holds the tested logic.

Enable through ``kv_connector_extra_config``:

    {
      "spec_name": "SessionKVOffloadingSpec",
      "spec_module_path": "budian.session_kv_spec",
      "session_kv_mode": "observe",   # observe | enforce
      ...
    }

Any failure while building the wrapper logs and returns the native CPU
manager, so the server keeps starting with plain offloading behaviour.
"""
import logging
import os
import time

from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

from .session_kv_factory import build_session_manager

logger = logging.getLogger(__name__)


class SessionKVOffloadingSpec(CPUOffloadingSpec):
    """CPU offloading spec whose manager also tracks sessions."""

    def get_manager(self):
        native = super().get_manager()
        try:
            return build_session_manager(native, self.extra_config, time.monotonic,
                                         secret=os.urandom(32))
        except Exception:
            logger.exception('session KV manager disabled; falling back to the native CPU manager')
            return native

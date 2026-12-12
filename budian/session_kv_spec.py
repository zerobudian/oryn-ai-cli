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

Observe-mode setup failures fall back to the native CPU manager. Enforce-mode
failures abort startup so that a requested retention policy is never silently
replaced with ordinary offloading.

Hybrid models (Qwen4: 30 GDN layers + the PLE short_conv layer, both
``MambaSpec``; ``vllm/models/qwen4_exp/nvidia/model.py:1008-1022``) have
recurrent-state offload groups whose chunks are not token-position KV. Their
group ids are resolved and passed as ``skip_groups`` so session bookkeeping
does not own or evict those state chunks. This is an explicit non-support
declaration, logged at startup, not a claim that Mamba state is session KV.
"""
import logging
import os
import time

from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

from .session_kv_factory import build_session_manager, resolve_skip_groups

logger = logging.getLogger(__name__)


class SessionKVOffloadingSpec(CPUOffloadingSpec):
    """CPU offloading spec whose manager also tracks sessions."""

    def get_manager(self):
        native = super().get_manager()
        try:
            skip_groups = resolve_skip_groups(self.extra_config, getattr(self.config, 'groups', ()))
            if skip_groups:
                logger.warning(
                    'session KV: offload groups %s carry recurrent/Mamba state (or a '
                    'one-chunk window); their keys are excluded from session bookkeeping '
                    'because hybrid Mamba-state session lifecycle is not supported',
                    skip_groups)
            return build_session_manager(native, self.extra_config, time.monotonic,
                                         secret=os.urandom(32), skip_groups=skip_groups)
        except Exception:
            if self.extra_config.get('session_kv_mode') == 'enforce':
                logger.exception('session KV enforce unavailable; refusing to start without eviction')
                raise
            logger.exception('session KV manager disabled; falling back to the native CPU manager')
            return native

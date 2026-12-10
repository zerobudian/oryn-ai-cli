# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by Budian AI: elide single-step cumulative products and reuse the computed token sum.
"""Hash-gated CPU arithmetic fast path; no CUDA kernel or sampling change."""
import hashlib
import importlib
import json
import os
from pathlib import Path

np = None  # Bound to the inspected upstream NumPy module only when enabled.
get_tp_group = None  # Bound to the same collective used by the inspected engine.


def environment(config, execution):
    from .speculation import enabled as mtp_enabled
    devices = execution.get('selected_gpus', [])
    # Null defers to the engine/profile default, which is the historical single
    # draft token this CPU fast path assumes; it must not read as "multiple".
    draft_tokens = 1 if config.mtp_draft_tokens is None else config.mtp_draft_tokens
    enabled = (mtp_enabled(config) and config.mtp_adaptive_verification and config.mtp_cpu_cost_optimization
               and draft_tokens == 1
               and config.rtx_architecture_optimization and execution.get('profile') == 'blackwell_sm120'
               and len(devices) == config.tensor_parallel_size
               and all(str(g.get('compute_capability')) == '12.0' for g in devices))
    return {'ORYN_AV_CPU_COST_OPTIMIZATION': '1' if enabled else '0'}


def install():
    global np, get_tp_group
    if (os.environ.get('ORYN_AV_CPU_COST_OPTIMIZATION') != '1' or
            os.environ.get('BUDIAN_RTX_COHORT_CAPABILITY') != '12.0' or
            os.environ.get('BUDIAN_RTX_OPTIMIZATION') == 'off'):
        return {'enabled': False, 'reason': 'disabled_or_non_sm120_cohort'}
    # No runtime code generation and no mutations to installed source files.
    try:
        module = importlib.import_module('vllm.v1.worker.gpu.spec_decode.adaptive_verification')
    except ImportError:
        return {'enabled': False, 'reason': 'upstream_api_unavailable'}
    filename = getattr(module, '__file__', None)
    if not isinstance(filename, str):
        return {'enabled': False, 'reason': 'upstream_source_unavailable'}
    path = Path(filename)
    spec = json.loads((Path(__file__).parent / 'patches/av-cpu-costs.json').read_text())
    mtp = json.loads((Path(__file__).parent / 'patches/mtp-sm120.json').read_text())
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return {'enabled': False, 'reason': 'upstream_source_unavailable'}
    if digest not in {spec['original_sha256'], spec['patched_sha256'], mtp['patched_sha256']}:
        return {'enabled': False, 'reason': 'unknown_upstream_hash', 'sha256': digest}
    cls = getattr(module, 'AdaptiveVerificationManager', None)
    if (cls is None or not callable(getattr(cls, 'get_num_tokens', None)) or not hasattr(module, 'np')
            or not callable(getattr(module, 'get_tp_group', None))):
        return {'enabled': False, 'reason': 'upstream_api_changed'}
    np = module.np
    get_tp_group = module.get_tp_group
    if digest == spec['patched_sha256']:
        return {'enabled': True, 'reason': 'matching_patched_source', 'gpu_speedup_measured': False}
    if cls.get_num_tokens is get_num_tokens_cpu:
        return {'enabled': True, 'reason': 'already_installed', 'gpu_speedup_measured': False}
    import inspect
    try:
        original = inspect.getsource(cls.get_num_tokens)
    except (OSError, TypeError):
        return {'enabled': False, 'reason': 'method_source_unavailable'}
    if spec['replacements'][0]['before'] not in original:
        return {'enabled': False, 'reason': 'method_already_modified'}
    cls.get_num_tokens = get_num_tokens_cpu
    return {'enabled': True, 'reason': 'hash_bound_single_step_elision', 'gpu_speedup_measured': False}


def get_num_tokens_cpu(
    self,
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
) -> int:
    """Token count once the draft budget is trimmed to fit.

    Stashes the chosen budget in ``_batch_budget`` for the compaction and
    reallocation that follow in the same step.
    """
    assert self.cost_tables is not None
    req_ids = list(num_tokens_per_req)
    num_reqs = len(req_ids)
    scheduled_tokens = np.fromiter(
        num_tokens_per_req.values(), dtype=np.int32, count=num_reqs
    )
    scheduled_drafts = np.fromiter(
        (len(draft_tokens.get(req_id, ())) for req_id in req_ids),
        dtype=np.int32,
        count=num_reqs,
    )
    num_non_draft_tokens = scheduled_tokens - scheduled_drafts
    slots = np.fromiter(
        map(self.req_states.req_id_to_index.__getitem__, req_ids),
        dtype=np.int32,
        count=num_reqs,
    )
    stale_confidences = self._stale_confidences[self._stale_idx].np[slots]
    if self.num_speculative_steps == 1:
        survival_probability = stale_confidences.astype(np.float64)
    else:
        survival_probability = np.cumprod(stale_confidences.astype(np.float64), axis=1)
    steps = np.arange(self.num_speculative_steps)
    valid = steps[None, :] < scheduled_drafts[:, None]
    scores = np.sort(survival_probability[valid])[::-1]
    num_non_draft_tokens_total = int(num_non_draft_tokens.sum())
    max_draft_budget = min(
        int(scheduled_drafts.sum()),
        max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),
    )
    scores = scores[:max_draft_budget]
    draft_cost_ms, verify_cost_ms = self.cost_tables
    num_sampling_requests = np.count_nonzero(
        self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
        >= self.req_states.prefill_len.np[slots]
    )
    num_tokens_to_estimated_accepted_tokens = np.concatenate(
        ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))
    )
    costs = (
        draft_cost_ms[len(req_ids)]
        + verify_cost_ms[
            num_non_draft_tokens_total : num_non_draft_tokens_total
            + max_draft_budget
            + 1
        ]
    )
    num_drafts_per_req = {
        req_id: int(num_drafts)
        for req_id, num_drafts in zip(req_ids, scheduled_drafts, strict=True)
    }
    num_non_draft_tokens_per_req = {
        req_id: int(num_tokens)
        for req_id, num_tokens in zip(req_ids, num_non_draft_tokens, strict=True)
    }
    draft_budget = int(np.argmax(num_tokens_to_estimated_accepted_tokens / costs))
    draft_budget = get_tp_group().broadcast_object(draft_budget, src=0)
    self._batch_budget = (
        num_drafts_per_req,
        num_non_draft_tokens_per_req,
        draft_budget,
    )
    return num_non_draft_tokens_total + draft_budget

"""Additive SM89 / SM120 policy derived from NVIDIA architecture documents.

No device-name or retail-VRAM table: modified cards use detected capacity.
SM100, SM121, Hopper, Ampere, ROCm and CPU keep their original defaults.
"""
import os

ADA = "8.9"
RTX_BLACKWELL = "12.0"


def eligible(devices):
    caps = {str(g.get("compute_capability")) for g in devices}
    return bool(devices) and len(caps) == 1 and next(iter(caps)) in {ADA, RTX_BLACKWELL}


def defaults(config, devices):
    if not eligible(devices):
        return {}
    cap = str(devices[0]["compute_capability"])
    # Total capacity is stable before/after load; extra VRAM is not assumed
    # to increase cores, cache, bandwidth or per-block shared memory.
    gib = min(g["total_mib"] for g in devices) / 1024
    if cap == ADA:
        budget = 2048 if gib <= 20 else (4096 if gib < 40 else 8192)
    else:
        # Mid-band thresholds tolerate driver-reserved VRAM on 48/96GB cards.
        budget = 4096 if gib < 40 else (8192 if gib < 80 else 16384)
    if config.max_model_len >= 65536 and config.max_num_seqs >= 16:
        budget = min(budget, 2048 if cap == ADA else 4096)
    from .speculation import enabled
    # A null draft-token setting defers to the engine/profile default; the graph
    # shapes below only need the historical single-token assumption.
    draft_tokens = 1 if config.mtp_draft_tokens is None else config.mtp_draft_tokens
    factor = 1 + draft_tokens if enabled(config) else 1
    sizes = sorted({n * factor for n in (1, 2, 4, 8, 16, 32, 64) if n <= config.max_num_seqs} | {config.max_num_seqs * factor})
    return {"max_num_batched_tokens": max(budget, config.max_num_seqs * factor),
            "cudagraph_capture_sizes": sizes}


def kernel_candidates(capability, operation):
    if capability == ADA:
        return {"mxfp4_moe": ("marlin",), "mxfp8_linear": ("marlin",)}.get(operation, ())
    if capability == RTX_BLACKWELL:
        return {"mxfp4_moe": ("b12x_bf16", "flashinfer_cutlass_bf16", "marlin"),
                "mxfp8_linear": ("b12x", "flashinfer_cutlass", "marlin")}.get(operation, ())
    return ()


def runtime_environment(config, execution):
    """Subprocess-only flags; never mutate the caller's environment."""
    if execution["profile"] == "portable" or not config.rtx_architecture_optimization:
        return {"BUDIAN_RTX_OPTIMIZATION": "off"}
    if eligible(execution["selected_gpus"]):
        return {"BUDIAN_RTX_COHORT_CAPABILITY": str(execution["selected_gpus"][0]["compute_capability"])}
    return {}


def worker_capability():
    if os.environ.get("BUDIAN_RTX_OPTIMIZATION", "auto") == "off":
        return None
    import torch
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    cap = f"{major}.{minor}"
    return cap if cap == RTX_BLACKWELL else None

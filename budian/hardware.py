import csv
import importlib.metadata
import io
import json
import math
import os
import subprocess
import sys
from .optimization import architecture
from .modes import gpu_target


def detect():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,compute_cap,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=15)
        rows = []
        for r in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
            rows.append(dict(index=int(r[0]), name=r[1], uuid=r[2], compute_capability=r[3],
                             driver=r[4], total_mib=float(r[5]), free_mib=float(r[6])))
        if any(not all(math.isfinite(g[k]) for k in ("total_mib", "free_mib")) or
               g["total_mib"] <= 0 or not 0 <= g["free_mib"] <= g["total_mib"] for g in rows):
            raise ValueError("invalid GPU memory telemetry")
        error = None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        rows, error = [], str(e)
    packages = {}
    for p in ("vllm", "torch"):
        try:
            packages[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            packages[p] = None
    cuda = None
    if packages["torch"]:
        try:
            probe = subprocess.run([sys.executable, "-c",
                "import torch,json;print(json.dumps({'build_cuda':torch.version.cuda,'available':torch.cuda.is_available(),'device_count':torch.cuda.device_count()}))"],
                capture_output=True, text=True, timeout=20, check=True)
            cuda = json.loads(probe.stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            cuda = {"available": False, "probe_failed": True}
    return {"gpus": rows, "packages": packages, "detection_error": error,
            "cuda_runtime": cuda, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "note": "compute capability does not establish native MX kernel availability; probe the installed backend on actual tensors"}


def recommend(report, hardware, config):
    t = report["text_config"]
    # Only ordinary full attention can use this estimate. Hybrid/state-space needs its own accounting.
    supported = not any(k in t for k in ("layer_types", "linear_num_key_heads", "ssm_cfg"))
    layers, heads, dim = t.get("num_hidden_layers"), t.get("num_key_value_heads"), t.get("head_dim")
    positive = lambda n: type(n) is int and n > 0
    hidden, attention_heads = t.get("hidden_size"), t.get("num_attention_heads")
    if dim is None and positive(hidden) and positive(attention_heads) and hidden % attention_heads == 0:
        dim = hidden // attention_heads
    kv_element_bytes = (4 if config.activation_dtype == "float32" else 2) if config.kv_cache_dtype in {"auto", "bfloat16"} else 1
    kv_per_token = 2 * layers * heads * dim * kv_element_bytes if supported and all(positive(n) for n in (layers, heads, dim)) else None
    result = {"weight_bytes_on_disk": report["weight_bytes"], "kv_bytes_per_token_per_sequence": kv_per_token,
              "status": "estimate_only", "gpu_recommendations": [],
              "assumptions": "single GPU; full-attention unsharded KV only; on-disk weights are a lower bound; 20% free memory reserved for runtime; no invented MX savings"}
    for gpu in hardware["gpus"]:
        budget = min(gpu["free_mib"] * 2**20, gpu["total_mib"] * 2**20 * gpu_target(config)) * 0.8
        remaining = budget - report["weight_bytes"]
        cap = max(0, min(config.max_model_len, int(remaining / (kv_per_token * config.max_num_seqs)))) if kv_per_token else None
        row = {"gpu": gpu["name"], "estimated_context_at_requested_concurrency": cap,
            "requested_concurrency": config.max_num_seqs, "weights_fit_lower_bound": remaining > 0,
            "precision": "preserve checkpoint format until kernels and quality are verified"}
        if architecture(gpu).startswith("blackwell"):
            row.update(precision="prefer NVFP4; fallback to standard FP4/MXFP4 with a separately exported checkpoint",
                       weight_format_preference=["NVFP4", "FP4"],
                       nvfp4_validation="not_tested_excluded",
                       preference_note="user-selected recommendation, not a measured advantage; estimates use the current checkpoint only",
                       fallback_policy="select a compatible standard FP4/MXFP4 checkpoint explicitly; no automatic conversion or model substitution")
        result["gpu_recommendations"].append(row)
    return result

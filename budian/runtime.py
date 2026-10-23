import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .hardware import detect
from .model import inspect_model

_children = {}


def command(config, report):
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
           "--model", config.repository.path, "--served-model-name", config.served_model_name,
           "--host", "127.0.0.1", "--port", str(config.backend_port),
           "--dtype", "bfloat16", "--max-model-len", str(config.max_model_len),
           "--max-num-seqs", str(config.max_num_seqs), "--tensor-parallel-size", str(config.tensor_parallel_size),
           "--gpu-memory-utilization", str(config.gpu_memory_utilization),
           "--kv-cache-dtype", config.kv_cache_dtype, "--disable-log-requests"]
    cmd.append("--no-enable-prefix-caching" if config.retention == "zdr" else "--enable-prefix-caching")
    if config.mtp_enabled:
        cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": config.mtp_draft_tokens})]
    # No --quantization override: the real checkpoint config selects the loader.
    return cmd


def preflight(config):
    report = inspect_model(config.repository.path, full_hash=True)
    hardware = detect()
    problems = []
    if not hardware["gpus"]:
        problems.append("NVIDIA GPU unavailable")
    if not hardware["packages"]["vllm"]:
        problems.append("vLLM not installed")
    if not hardware["packages"].get("torch") or not (hardware.get("cuda_runtime") or {}).get("available"):
        problems.append("CUDA-enabled PyTorch runtime unavailable or unverified")
    if len(hardware["gpus"]) < config.tensor_parallel_size:
        problems.append("tensor parallel size exceeds detected GPU count")
    if report["adapter_config"] or report["unmerged_adapter_tensors"]:
        problems.append("unmerged LoRA checkpoint: provide a separately validated merged checkpoint")
    text_limit = report["text_config"].get("max_position_embeddings")
    if not isinstance(text_limit, int) or text_limit < config.max_model_len:
        problems.append("model configuration does not establish requested context length; no automatic RoPE override")
    try:
        evidence = json.loads(Path(config.evidence_path).read_text())
    except (OSError, ValueError):
        evidence = {}
    if not isinstance(evidence, dict):
        evidence = {}
    expected = {"fingerprint": report["fingerprint"], "vllm_version": hardware["packages"]["vllm"],
                "torch_version": hardware["packages"].get("torch"),
                "cuda_runtime": hardware.get("cuda_runtime"),
                "cuda_visible_devices": hardware.get("cuda_visible_devices"),
                "gpu_names": [g["name"] for g in hardware["gpus"]],
                "drivers": [g["driver"] for g in hardware["gpus"]],
                "compute_capabilities": [g["compute_capability"] for g in hardware["gpus"]],
                "max_model_len": config.max_model_len, "max_num_seqs": config.max_num_seqs,
                "kv_cache_dtype": config.kv_cache_dtype, "mtp_enabled": config.mtp_enabled,
                "tensor_parallel_size": config.tensor_parallel_size,
                "gpu_memory_utilization": config.gpu_memory_utilization, "retention": config.retention,
                "vision_enabled": config.vision_enabled}
    if evidence.get("environment") != expected:
        problems.append("evidence environment/model/config mismatch or missing evidence")
    checks = ["lora_merge_provenance", "architecture_supported", "kernel_execution", "quality", "context_stability"]
    if config.mtp_enabled:
        checks += ["mtp_weights_loaded", "mtp_quality", "mtp_decode_benchmark"]
    if config.kv_cache_dtype != "auto":
        checks += ["kv_scale_quality"]
    if config.retention != "zdr":
        checks += ["cache_salt_isolation", "idle_prefix_reset", "state_cache_coverage"]
    if config.vision_enabled:
        checks += ["vision_weights_and_input"]
    results = evidence.get("checks", {})
    if not isinstance(results, dict):
        results = {}
    for check in checks:
        if results.get(check) != "passed":
            problems.append(f"verification missing: {check}")
    mapping = evidence.get("precision_map", {})
    if not isinstance(mapping, dict):
        mapping = {}
    if set(mapping) != set(report["tensors"]):
        problems.append("precision_map must cover every actual tensor exactly")
    elif any(not isinstance(v, dict) or not all(v.get(k) for k in ("storage", "compute", "kernel", "evidence")) for v in mapping.values()):
        problems.append("precision_map entries require storage/compute/kernel/evidence")
    return {"ready": not problems, "problems": problems, "expected_environment": expected,
            "command": command(config, report), "hardware": hardware}


def start(config, config_path):
    result = preflight(config)
    if not result["ready"]:
        raise ValueError("; ".join(result["problems"]))
    if not os.environ.get(config.api_key_env):
        raise ValueError(f"set {config.api_key_env} for gateway authentication")
    state = Path(config.state_dir)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "service.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if status(config).get("running"):
            raise ValueError("service already running")
        (state / "health.json").write_text(json.dumps({"phase": "starting"}))
        child = subprocess.Popen([sys.executable, "-m", "budian.worker", str(Path(config_path).resolve())],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=True)
        _children[child.pid] = child
        # PID plus Linux start time prevents killing an unrelated recycled PID.
        record = {"pid": child.pid, "start_ticks": process_ticks(child.pid)}
        (state / "service.json").write_text(json.dumps(record))
    time.sleep(0.3)
    if child.poll() is not None:
        raise ValueError("supervisor exited during startup; inspect budian status (no content logs in ZDR)")
    return status(config)


def process_ticks(pid):
    try:
        parts = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if parts[0] == "Z" else parts[19]
    except (OSError, IndexError):
        return None


def status(config):
    for pid, child in list(_children.items()):
        if child.poll() is not None:
            del _children[pid]
    state = Path(config.state_dir)
    try:
        record = json.loads((state / "service.json").read_text())
        running = record["start_ticks"] is not None and process_ticks(record["pid"]) == record["start_ticks"]
    except (OSError, ValueError, KeyError):
        record, running = {}, False
    try:
        health = json.loads((state / "health.json").read_text())
        if not running and health.get("phase") in {"ready", "loading", "starting"}:
            health = {"phase": "exited", "last_phase": health["phase"]}
    except (OSError, ValueError):
        health = {}
    return {"running": running, **record, **health}


def stop(config):
    record = status(config)
    if record["running"]:
        os.killpg(record["pid"], signal.SIGTERM)
    return {"stop_requested": record["running"]}

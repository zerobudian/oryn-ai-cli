import fcntl
import importlib.metadata
import importlib.util
import json
import os
import platform
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from .hardware import detect
from .model import inspect_model, native_loading
from .optimization import resolve, selected_devices
from .decision_models import local_manifest
from .protocol import resolve_protocol
from .speculation import plan as speculation_plan, installed_support
from .host_kv import plan as host_kv_plan, gpu_utilization
from .cuda_compat import plan as cuda_plan, toolkit, native_fp4_readiness
from .backends import selected, memory_kv_enabled
from .upstream_patches import policy as patch_policy

_children = {}


def write_metadata(path, value, *, durable=False):
    """Readers see either complete state generation, never a truncated write."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", prefix=".oryn-state-", dir=path.parent,
                                         delete=False, encoding="utf-8") as f:
            temporary = Path(f.name)
            json.dump(value, f, allow_nan=False)
            if durable:
                f.flush()
                os.fsync(f.fileno())
        os.replace(temporary, path)
        if durable:
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def command(config, report, execution=None, host=None, config_path=None):
    if selected(config) == 'mlx':
        return [sys.executable, '-m', 'budian.mlx_backend', '--config',
                str(Path(config_path).resolve()) if config_path else '<saved-config-path>']
    execution = execution or resolve(config, detect())
    host = host_kv_plan(config) if host is None else host
    utilization = gpu_utilization(config, execution.get('selected_gpus', []))
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
           "--model", config.repository.path, "--served-model-name", config.served_model_name,
           "--host", "127.0.0.1", "--port", str(config.backend_port),
           "--dtype", config.activation_dtype, "--max-model-len", '-1' if config.auto_fit_context else str(config.max_model_len),
           "--max-num-seqs", str(config.max_num_seqs), "--tensor-parallel-size", str(config.tensor_parallel_size),
           "--gpu-memory-utilization", str(utilization),
           "--kv-cache-dtype", "auto" if config.kv_cache_dtype == "bfloat16" else config.kv_cache_dtype,
           "--no-enable-log-requests"]
    if host['enabled']:
        cmd += ['--kv-transfer-config', json.dumps(host['engine_options']['kv_transfer_config'])]
    if config.vision_enabled:
        cmd += ["--mm-processor-cache-gb", "0", '--limit-mm-per-prompt', json.dumps({'image': config.vision_max_images})]
    cmd.append('--enable-prefix-caching' if memory_kv_enabled(config) else '--no-enable-prefix-caching')
    mtp = speculation_plan(config)
    if mtp['mode'] != 'disabled':
        cmd += ["--speculative-config", json.dumps(mtp["speculative_config"])]
        if mtp["engine_options"]:
            cmd += ["--compilation-config", json.dumps(mtp["engine_options"]["compilation_config"])]
    if config.safety_backend != "disabled":
        cmd += ["--middleware", "budian.local_safety.LocalSafetyMiddleware"]
    if memory_kv_enabled(config) or config.vision_enabled:
        cmd += ["--middleware", "budian.backend_cache.BackendCacheMiddleware"]
    protocol = resolve_protocol(config)
    if protocol["enable_auto_tool_choice"]:
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", protocol["tool_call_parser"]]
    if protocol["reasoning_parser"]:
        cmd += ["--reasoning-parser", protocol["reasoning_parser"]]
    for name, value in execution["options"].items():
        flags = {"chunked_prefill": "--enable-chunked-prefill", "enforce_eager": "--enforce-eager",
                 "max_num_batched_tokens": "--max-num-batched-tokens", "attention_backend": "--attention-backend", "moe_backend": "--moe-backend",
                 "cudagraph_capture_sizes": "--cudagraph-capture-sizes"}
        flag = flags[name]
        if type(value) is bool:
            cmd.append(flag if value else "--no-" + flag[2:])
        elif isinstance(value, list):
            cmd += [flag, *map(str, value)]
        else:
            cmd += [flag, str(value)]
    native = report.get("native_loading") if "native_loading" in report else native_loading(config.repository.path)
    if native and native["explicit_loader_required"]:
        # Sidecar-only ModelOpt exports need a loader hint. It comes from the
        # actual producer/algorithm metadata, never a generic FP4 override.
        cmd += ["--quantization", native["loader"]]
    return cmd


def preflight(config):
    if selected(config) == 'mlx':
        from .apple import preflight as apple_preflight
        report = apple_preflight(config)
        if config.auto_fit_context:
            report['problems'].append('automatic context fitting requires vLLM; choose a fixed length on MLX')
            report['ready'] = False
        report['command'] = command(config, {})
        return report
    report = inspect_model(config.repository.path, full_hash=True)
    from .service_profile import profile
    service_configuration = profile(config)
    hardware = detect()
    execution = resolve(config, hardware)
    visible = selected_devices(hardware)
    problems = list(execution["problems"])
    cuda = cuda_plan(config, hardware)
    problems.extend(cuda['problems'])
    native_fp4 = native_fp4_readiness(report.get('native_loading'), hardware, toolkit(), config.attention_backend)
    problems.extend(native_fp4['problems'])
    patched = patch_policy(config, hardware)
    problems.extend(patched['problems'])
    mtp = speculation_plan(config)
    if mtp["mode"] == "adaptive" and not installed_support():
        problems.append("installed vLLM lacks inspected native MTP adaptive verification support; upgrade vLLM or disable mtp_adaptive_verification")
    if not hardware["gpus"]:
        problems.append("NVIDIA GPU unavailable")
    if not hardware["packages"]["vllm"]:
        problems.append("vLLM not installed")
    if not hardware["packages"].get("torch") or not (hardware.get("cuda_runtime") or {}).get("available"):
        problems.append("CUDA-enabled PyTorch runtime unavailable or unverified")
    if importlib.util.find_spec('flashinfer') is not None and shutil.which('ninja') is None:
        problems.append("flashinfer sampling JIT needs ninja; add the vLLM environment bin directory to PATH "
                        "or set VLLM_USE_FLASHINFER_SAMPLER=0")
    if len(visible) < config.tensor_parallel_size:
        problems.append("tensor parallel size exceeds detected GPU count")
    if report["adapter_config"] is not None or report["unmerged_adapter_tensors"]:
        problems.append("unmerged LoRA checkpoint: provide a separately validated merged checkpoint")
    if (report.get("quantization_config") or {}).get("quant_method") == "budian_mx":
        from .vllm_plugin import validate_groups
        validate_groups(report["quantization_config"])
        plugins = importlib.metadata.entry_points(group="vllm.general_plugins")
        if not any(p.name == "budian_mx" for p in plugins):
            problems.append("install Budian wheel to register the budian_mx vLLM plugin")
        allowed = os.environ.get("VLLM_PLUGINS")
        if allowed is not None and "budian_mx" not in allowed.split(","):
            problems.append("VLLM_PLUGINS excludes the required budian_mx plugin")
        if config.activation_dtype != "bfloat16":
            problems.append("budian_mx kernels require bfloat16 activation; convert a high precision checkpoint for other paths")
    text_limit = report["text_config"].get("max_position_embeddings")
    if type(text_limit) is not int or text_limit < (1 if config.auto_fit_context else config.max_model_len):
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
    expected["execution_signature"] = execution["signature"]
    if config.auto_fit_context:
        expected['context_auto_fit'] = True
    from .modes import resource_policy
    expected['resource_policy'] = resource_policy(config)
    from .admission import policy as admission_policy
    expected['admission_policy'] = admission_policy(config)
    if mtp['mode'] == 'adaptive':
        expected['mtp_cpu_cost_optimization'] = config.mtp_cpu_cost_optimization
    if config.vision_enabled:
        expected['vision_limits'] = {name: getattr(config, name) for name in
                                     ('vision_max_images', 'vision_max_image_bytes')}
    if cuda['applicable']:
        expected['cuda_version_policy'] = cuda
    expected["protocol"] = resolve_protocol(config)
    expected["mtp_plan"] = mtp
    if config.mtp_nonblocking_confidence_copy:
        expected['upstream_patch_policy'] = patched
    awq_experiment = os.environ.get('ORYN_AWQ_CHUNKED_REPACK') == '1'
    if awq_experiment:
        from .upstream_patches import manifest
        awq_manifest = manifest('awq-sm89-chunked')
        expected['awq_chunked_repack'] = {'requested': True,
                                         'candidate_patch_sha256': awq_manifest['patched_sha256']}
    expected['host_kv_plan'] = host_kv_plan(config)
    try:
        expected["local_safety"] = local_manifest(config)
        if config.safety_backend != "disabled" and expected["local_safety"]["sdk_version"] is None:
            problems.append("local decision SDK is not installed")
    except ValueError as e:
        expected["local_safety"] = {"backend": config.safety_backend, "unavailable": True}
        problems.append(str(e))
    evidence_problems = []
    native = report.get("native_loading")
    if native:
        evidence_problems.append("NVFP4 is reserved native-loader compatibility, excluded from the INT4/MXFP4 release validation matrix")
    if evidence.get("environment") != expected:
        evidence_problems.append("evidence environment/model/config mismatch or missing evidence")
    checks = ["lora_merge_provenance", "architecture_supported", "kernel_execution", "quality", "context_stability"]
    if mtp['mode'] != 'disabled':
        checks += ["mtp_weights_loaded", "mtp_quality", "mtp_decode_benchmark"]
        if mtp["mode"] == "adaptive":
            checks += ["mtp_adaptive_kernel_execution", "mtp_adaptive_quality", "mtp_adaptive_benchmark"]
        if config.mtp_nonblocking_confidence_copy:
            checks += ['mtp_nonblocking_d2h_stability', 'mtp_nonblocking_d2h_benchmark']
    if awq_experiment:
        checks += ['awq_chunked_installed_source', 'awq_chunked_cuda_bitwise',
                   'awq_chunked_loading_stability', 'awq_chunked_memory_benchmark']
    if config.kv_cache_dtype != "auto":
        checks += ["kv_scale_quality"]
    if memory_kv_enabled(config):
        checks += ["cache_salt_isolation", "idle_prefix_reset", "state_cache_coverage"]
    if config.vision_enabled:
        checks += ["vision_weights_and_input"]
    if config.adaptive_admission:
        checks += ['adaptive_admission_load_and_cancellation']
    if config.safety_backend != "disabled":
        checks += ["local_safety_quality", "local_safety_latency", "local_safety_no_network", "local_safety_author_parity"]
    results = evidence.get("checks", {})
    if not isinstance(results, dict):
        results = {}
    for check in checks:
        if results.get(check) != "passed":
            evidence_problems.append(f"verification missing: {check}")
    mapping = evidence.get("precision_map", {})
    if not isinstance(mapping, dict):
        mapping = {}
    if set(mapping) != set(report["tensors"]):
        evidence_problems.append("precision_map must cover every actual tensor exactly")
    elif any(not isinstance(v, dict) or not all(v.get(k) for k in ("storage", "compute", "kernel", "evidence")) for v in mapping.values()):
        evidence_problems.append("precision_map entries require storage/compute/kernel/evidence")
    if config.verification_mode == "verified":
        problems.extend(evidence_problems)
    return {"ready": not problems, "problems": problems, "warnings": evidence_problems if config.verification_mode == "standard" else [],
            "verification_status": "unverified" if evidence_problems else "evidence_matched_not_independently_verified",
            "expected_environment": expected,
            "command": command(config, report, execution), "hardware": hardware, "execution": execution,
            "cuda_version_policy": cuda, "native_fp4": native_fp4, "service_configuration": service_configuration,
            "context_plan": {'target_tokens': config.max_model_len, 'model_reported_tokens': text_limit,
                             'mode': 'vllm_kv_auto_fit' if config.auto_fit_context else 'fixed',
                             'effective_tokens': None}}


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
        write_metadata(state / "health.json", {"phase": "starting"})
        child = subprocess.Popen([sys.executable, "-m", "budian.worker", str(Path(config_path).resolve())],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=True)
        _children[child.pid] = child
        # PID plus Linux start time prevents killing an unrelated recycled PID.
        record = {"pid": child.pid, "start_ticks": process_ticks(child.pid)}
        try:
            write_metadata(state / "service.json", record)
        except BaseException:
            # The child is still behind our lifecycle lock and cannot have
            # launched its backend. Never leave an untracked supervisor alive.
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            _children.pop(child.pid, None)
            raise
    def reap_child():
        # A detached service may remove its state record just before exiting.
        # Reap it even if the caller never asks for status again.
        child.wait()
        _children.pop(child.pid, None)
    threading.Thread(target=reap_child, name='oryn-service-reaper', daemon=True).start()
    time.sleep(0.3)
    if child.poll() is not None:
        raise ValueError("supervisor exited during startup; inspect budian status (no content logs in ZDR)")
    return status(config)


def process_ticks(pid):
    if type(pid) is not int or pid <= 0:
        return None
    if platform.system() == 'Darwin':
        try:
            import psutil
            process = psutil.Process(pid)
            if process.status() == psutil.STATUS_ZOMBIE:
                return None
            return str(int(process.create_time() * 1_000_000))
        except ImportError:
            return None
        except (psutil.Error, OSError):
            return None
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
        if not isinstance(record, dict):
            raise ValueError("invalid service record")
        ticks = record.get("start_ticks")
        running = isinstance(ticks, str) and ticks.isdigit() and process_ticks(record.get("pid")) == ticks
    except (OSError, ValueError, KeyError):
        record, running = {}, False
    try:
        health = json.loads((state / "health.json").read_text())
        if not isinstance(health, dict):
            raise ValueError("invalid health record")
        if not running and health.get("phase") in {"ready", "loading", "starting", "binding", "recovering", "applying_context_ceiling"}:
            health = {"phase": "exited", "last_phase": health["phase"]}
    except (OSError, ValueError):
        health = {}
    return {**health, **record, "running": running}


def claim_service(config):
    """Register foreground and detached supervisors under the same lifecycle lock."""
    state = Path(config.state_dir)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "service.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        current = status(config)
        pid = os.getpid()
        if current["running"] and current.get("pid") != pid:
            raise ValueError("service already running")
        ticks = process_ticks(pid)
        if ticks is None:
            raise ValueError("cannot establish supervisor process identity on this platform")
        write_metadata(state / "service.json", {"pid": pid, "start_ticks": ticks})
        write_metadata(state / "health.json", {"phase": "starting"})


def release_service(config):
    state = Path(config.state_dir)
    with (state / "service.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        current = status(config)
        if current.get("pid") == os.getpid():
            if current.get("phase") in {"ready", "loading", "starting", "binding", "stopping", "recovering", "applying_context_ceiling"}:
                write_metadata(state / "health.json", {"phase": "stopped"})
            # Removing the service record publishes "not running". Do it
            # only after the last state write so observers cannot race cleanup.
            (state / "service.json").unlink(missing_ok=True)


def stop(config):
    state = Path(config.state_dir)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "service.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        record = status(config)
        if record["running"]:
            # The supervisor owns backend-group cleanup. A foreground CLI can
            # share the terminal's process group, so never signal its group.
            try:
                os.kill(record["pid"], signal.SIGTERM)
            except ProcessLookupError:
                return {"stop_requested": False}
    return {"stop_requested": record["running"]}

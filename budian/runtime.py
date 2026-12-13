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

from .hardware import detect, host_ngram_requirement, recommend
from .model import inspect_model, native_loading
from .optimization import declared_profile, resolve, selected_devices, effective_kv_dtype
from .decision_models import local_manifest
from .protocol import resolve_protocol
from .speculation import plan as speculation_plan, installed_support
from .host_kv import plan as host_kv_plan, gpu_utilization
from .cuda_compat import plan as cuda_plan, toolkit, native_fp4_readiness
from .backends import selected, memory_kv_enabled
from .upstream_patches import policy as patch_policy
from . import model_profile as model_profiles
from .config import NATIVE_CONTEXT_CEILING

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


def model_profile(config, report=None):
    return declared_profile(config, report)


def installed_engine_root():
    """Filesystem location of the installed vLLM package, or ``None`` (no import)."""
    try:
        root = Path(importlib.metadata.distribution('vllm').locate_file('vllm'))
        if root.is_dir():
            return str(root)
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        spec = importlib.util.find_spec('vllm')
        if spec is not None and spec.origin:
            return str(Path(spec.origin).parent)
    except (ValueError, ImportError, OSError):
        pass
    return None


def installed_qsa_sm12_nvfp4_support(root):
    """Probe the installed source for the Qwen4 SM12x NVFP4 QSA path."""
    if not root:
        return False
    base = Path(root) / 'models' / 'qwen4_exp' / 'nvidia'
    try:
        qsa = (base / 'qsa.py').read_text(encoding='utf-8')
        kernel = base / 'ops' / 'qsa_nvfp4_triton.py'
        return kernel.is_file() and 'qsa_nvfp4_triton(' in qsa and 'has_device_capability(110)' in qsa
    except OSError:
        return False


def engine_environment(config, report=None):
    """Backend environment declared by the target's upstream recipe.

    Returned, never applied to this process: callers pass it explicitly to the
    child process.  A configured boolean override wins over the declared value.
    """
    profile = model_profile(config, report)
    environment = {}
    if profile is not None and profile.engine is not None:
        environment.update({str(name): str(value) for name, value in profile.engine.environment.items()})
    qwen4 = bool(profile is not None and (model_profiles.is_qwen4(profile.model_type)
                                          or model_profiles.is_qwen4(profile.text_model_type)))
    metadata = report.get('native_loading') if isinstance(report, dict) else None
    if metadata is None and qwen4 and getattr(config.repository, 'path', ''):
        metadata = native_loading(config.repository.path)
    nvfp4 = isinstance(metadata, dict) and metadata.get('format') == 'NVFP4' and metadata.get('supported')
    automatic = (config.kv_cache_dtype == 'auto' and config.moe_backend == 'auto'
                 and config.quantization_override is None)
    if qwen4 and (config.model_identity == 'oryn' or (nvfp4 and automatic)):
        # Upstream #59460 prevents scheme fallback; b12x's override otherwise
        # forces 16-bit activations even for an NVFP4 W4A4 checkpoint. These
        # controls do not prove QSA precision or prevent every emulation path.
        environment['VLLM_STRICT_QUANT_SCHEME'] = '1'
        environment['VLLM_B12X_MOE_FP4_FORCE_A16'] = '0'
    if config.vllm_rust_frontend is not None:
        environment['VLLM_USE_RUST_FRONTEND'] = '1' if config.vllm_rust_frontend else '0'
    return environment


def target_kv_dtype(config, profile, devices):
    """KV cache dtype for the argv and evidence, including family constraints.

    ``fp8_e5m2`` remains a loadable configuration for legacy checkpoints, but
    Qwen4's QSA implementation only accepts auto/bfloat16/fp8/fp8_e4m3/nvfp4
    (``models/qwen4_exp/nvidia/qsa.py``).  A Qwen4 target never mounts the
    rejected token: the argv falls back to ``fp8`` while
    :func:`qwen4_precision_problems` turns the same policy into a blocking,
    actionable preflight error.  Config validation has no model context, so the
    family decision lives here instead of ``Config.validate``.
    """
    dtype, policy = effective_kv_dtype(config, profile, devices)
    qwen4 = bool(profile is not None and (model_profiles.is_qwen4(profile.model_type) or
                                          model_profiles.is_qwen4(profile.text_model_type)))
    if qwen4 and policy.get("requested") == "fp8_e5m2":
        policy.update(selected="fp8", reason="qwen4_qsa_rejects_fp8_e5m2",
                      engine_supported=False, verification="unsupported")
        return "fp8", policy
    return dtype, policy


def engram_config_value(config, profile):
    """Resolve the ``--engram-config`` value and its policy.

    Qwen4 declares PLE / n-gram lookup layers whose table is kept in host
    memory.  Oryn passes ``{"cpu_offload": true}`` explicitly instead of relying
    on the upstream ``EngramConfig`` default.  The flag is never forwarded for a
    model without declared n-gram layers: upstream refuses to start in that
    case, so an explicit request is reported and skipped.
    """
    explicit = getattr(config, "engram_config", None)
    declared = bool(profile is not None and getattr(profile, "engram", False))
    target = bool(profile is not None and (model_profiles.is_qwen4(profile.model_type) or
                                           model_profiles.is_qwen4(profile.text_model_type)))
    if explicit is not None:
        value = dict(explicit)
        if declared and target:
            storage = ('disk' if value.get('disk_offload', False) else
                       'ram' if value.get('cpu_offload', True) else 'gpu')
            return value, {"source": "config", "value": value,
                           "cpu_offload": storage == 'ram', "storage": storage}
        return None, {"source": "config", "value": value, "ignored": True,
                      "reason": "engram_config_ignored_without_declared_ngram_layers"}
    if declared and target:
        value = {"cpu_offload": True}
        return value, {"source": "model_profile", "value": value, "cpu_offload": True, "storage": "ram",
                       "note": "explicit host offload; upstream defaults cpu_offload to True but Oryn "
                               "does not rely on that default"}
    return None, None


def command(config, report, execution=None, host=None, config_path=None):
    if selected(config) == 'mlx':
        return [sys.executable, '-m', 'budian.mlx_backend', '--config',
                str(Path(config_path).resolve()) if config_path else '<saved-config-path>']
    execution = execution or resolve(config, detect())
    profile = model_profile(config, report)
    declared = profile.engine if profile is not None else None
    target = bool(profile is not None and (model_profiles.is_qwen4(profile.model_type) or
                                           model_profiles.is_qwen4(profile.text_model_type)))
    host = host_kv_plan(config) if host is None else host
    utilization = gpu_utilization(config, execution.get('selected_gpus', []))
    # Upstream auto-fit is requested with -1: vllm/config/model.py declares
    # ``max_model_len: int = Field(default=None, ge=-1)`` and the KV planner
    # triggers on ``original_max_model_len == -1``. There is no "auto" token and
    # the argparse value is an int, so "auto" would make the engine refuse to
    # start. The profile's ``max_model_len_auto`` declaration records that the
    # upstream recipe allows auto-fitting; it is reported in the preflight
    # context plan, not translated into a distinct argv value.
    max_model_len = '-1' if config.auto_fit_context else str(config.max_model_len)
    # Declared defaults stay subject to a hardware capability check; an
    # explicit config value is still reported rather than silently replaced.
    kv_cache_dtype, _kv_policy = target_kv_dtype(config, profile,
                                                 execution.get("selected_gpus") or [])
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
           "--model", config.repository.path, "--served-model-name", config.served_model_name,
           "--host", "127.0.0.1", "--port", str(config.backend_port),
           "--dtype", config.activation_dtype, "--max-model-len", max_model_len,
           "--max-num-seqs", str(config.max_num_seqs), "--tensor-parallel-size", str(config.tensor_parallel_size),
           "--gpu-memory-utilization", str(utilization),
           *(["--kv-cache-dtype", kv_cache_dtype] if kv_cache_dtype else []),
           "--no-enable-log-requests"]
    # Upstream recipe base args / accelerator switches declared by the target.
    trust_remote_code = config.trust_remote_code
    if trust_remote_code is None and declared is not None:
        trust_remote_code = declared.trust_remote_code
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    disable_flashinfer_autotune = config.disable_flashinfer_autotune
    if disable_flashinfer_autotune is None and declared is not None:
        disable_flashinfer_autotune = declared.disable_flashinfer_autotune
    if disable_flashinfer_autotune:
        # Pinned argparse registers --enable-flashinfer-autotune through
        # KernelConfig; FlexibleArgumentParser installs EnableDisableAction,
        # which derives --disable-flashinfer-autotune as the negative alias
        # (and keeps --no-enable-flashinfer-autotune as the legacy spelling).
        cmd.append("--disable-flashinfer-autotune")
    indexer_kv_dtype = config.indexer_kv_dtype
    if indexer_kv_dtype is None and declared is not None:
        indexer_kv_dtype = declared.indexer_kv_dtype
    if indexer_kv_dtype:
        # The upstream recipe mounts this as a dotted key/value pair.
        cmd += ["--attention-config.indexer_kv_dtype", indexer_kv_dtype]
    engram, _engram_policy = engram_config_value(config, profile)
    if engram is not None:
        # Host-resident n-gram/PLE table; declared explicitly, not left to the
        # upstream EngramConfig default.
        cmd += ["--engram-config", json.dumps(engram, sort_keys=True)]
    if host['enabled']:
        cmd += ['--kv-transfer-config', json.dumps(host['engine_options']['kv_transfer_config'])]
    if config.vision_enabled:
        cmd += ["--mm-processor-cache-gb", "0", '--limit-mm-per-prompt',
                json.dumps({'image': config.vision_max_images, 'video': config.vision_max_videos})]
    elif target and profile.vision:
        # Skip the vision tower for text-only serving; the checkpoint still
        # declares it, so the skip must be an explicit engine flag.
        cmd.append('--language-model-only')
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
    # Targets such as Qwen4 bind their attention backend inside the model
    # implementation, so an explicit --attention-backend never reaches it.
    skipped = {"attention_backend"} if target else set()
    for name, value in execution["options"].items():
        flags = {"chunked_prefill": "--enable-chunked-prefill", "enforce_eager": "--enforce-eager",
                 "max_num_batched_tokens": "--max-num-batched-tokens", "attention_backend": "--attention-backend", "moe_backend": "--moe-backend",
                 "cudagraph_capture_sizes": "--cudagraph-capture-sizes"}
        if name in skipped:
            continue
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
    if config.quantization_override:
        # Only an explicit config value reaches the engine; serialized as the
        # dict the upstream --quantization-config flag accepts (pending_verification).
        cmd += ["--quantization-config", json.dumps(config.quantization_override, sort_keys=True)]
    return cmd


def qwen4_precision_problems(config, declared, execution, kv_dtype=None):
    """Keep direct worker launches subject to the same QSA limits as preflight."""
    if declared is None or not (model_profiles.is_qwen4(declared.model_type) or
                                model_profiles.is_qwen4(declared.text_model_type)):
        return []
    resolved_dtype, kv_policy = target_kv_dtype(config, declared,
                                                execution.get("selected_gpus") or [])
    if kv_dtype is None:
        kv_dtype = resolved_dtype
    problems = []
    if kv_policy.get("reason") == "qwen4_qsa_rejects_fp8_e5m2":
        # Config validation accepts fp8_e5m2 for legacy checkpoints only; a
        # Qwen4 checkpoint must fail before the engine loads weights.
        problems.append(
            "Qwen4 QSA does not accept fp8_e5m2 KV cache; set kv_cache_dtype to "
            "fp8, fp8_e4m3, bfloat16 or nvfp4 (the QSA whitelist stops at "
            "fp8_e4m3). Legacy non-Qwen4 checkpoints keep supporting fp8_e5m2")
    if (kv_dtype == "nvfp4" and kv_policy.get("engine_supported") is False
            and kv_policy.get("hardware") != "not_detected"):
        # An explicit NVFP4 request on a shape the pinned QSA gate rejects would
        # otherwise reach the engine and fail after weight loading.
        problems.append(
            "NVFP4 KV is only engine-supported by Qwen4 QSA with head_dim=256 on "
            f"capability 8.9 through 12.x; detected head_dim={kv_policy.get('head_dim')!r} "
            f"on {kv_policy.get('detected_compute_capabilities')}. Choose fp8, "
            "fp8_e4m3 or bfloat16, or use a checkpoint with QSA NVFP4 geometry")
    if config.activation_dtype != 'bfloat16':
        problems.append('Qwen4 QSA requires bfloat16 activation dtype; its sensitive layers remain BF16')
    if config.model_identity == 'oryn':
        problems.append('strict Oryn native 4-bit trunk and KV arithmetic is not verified in the pinned engine')
    if (config.model_identity == 'oryn' and kv_dtype == 'nvfp4'
            and any(str(gpu.get('compute_capability', '')).startswith('12.')
                    for gpu in execution.get('selected_gpus', []))):
        problems.append('strict Oryn native FP4 compute is unavailable: the pinned SM12x QSA kernel decodes NVFP4 KV to FP16 before attention arithmetic')
    return problems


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
    # The effective KV dtype is what the argv and the evidence must both bind,
    # including a declared default that hardware capability can overrule.
    declared = model_profile(config, report)
    qwen4_target = bool(declared is not None and
                        (model_profiles.is_qwen4(declared.model_type) or
                         model_profiles.is_qwen4(declared.text_model_type)))
    kv_dtype, kv_policy = target_kv_dtype(config, declared, execution.get("selected_gpus") or [])
    visible = selected_devices(hardware)
    problems = list(execution["problems"])
    if config.session_kv_mode == 'enforce':
        problems.append('session KV enforcement is unavailable: native GPU block ownership and CPU eviction are not yet bound')
    problems.extend(qwen4_precision_problems(config, declared, execution, kv_dtype))
    ple_dtype = (report.get('ple_embedding_dtype') or report.get('text_config', {}).get('ple_embedding_dtype') or
                 (report.get('native_loading') or {}).get('ple_embedding_dtype'))
    if qwen4_target and ple_dtype not in (None, 'nvfp4', 'float8_e4m3fn'):
        problems.append(f'installed Qwen4 PLE loader does not support declared format {ple_dtype!r}; refusing an incompatible load')
    # The engine fits available KV capacity; the configured policy ceiling is
    # enforced by the worker before the service becomes ready.
    context_target = config.max_model_len
    capability_warnings = []
    if qwen4_target and config.repository.path:
        from . import ple_layout
        try:
            layout = ple_layout.inspect(config.repository.path,
                                        tensor_names=report.get('tensors'))
        except (OSError, ValueError, TypeError, RecursionError):
            layout = None
        if layout is not None and layout.present:
            for issue in ple_layout.preparation_issues(
                    layout, patch_support=ple_layout.installed_patch_support()):
                (problems if issue['blocking'] else capability_warnings).append(issue['message'])
    if (qwen4_target and kv_dtype == 'nvfp4'
            and any(str(gpu.get('compute_capability', '')).startswith('12.')
                    for gpu in execution.get('selected_gpus', []))):
        capability_warnings.append('SM12x QSA stores NVFP4 KV but decodes it to FP16 for attention; 4-bit KV storage does not prove FP4 attention arithmetic')
    if qwen4_target and config.cpu_kv_cache_gib != 0:
        capability_warnings.append('Qwen4 QSA CPU KV connector compatibility is unverified: the backend declares no per-layer connector support; native offload copies cache pages globally and requires GPU validation')
    if execution.get("attention_backend_ignored"):
        # Qwen4's QSA layers bind their own attention backend, so the flag never
        # reaches them; command() omits it and this warning records why.
        capability_warnings.append(
            "attention backend %s is not passed: Qwen4 QSA binds its own attention "
            "backend (qwen4_qsa_binds_attention_backend)"
            % execution["attention_backend_ignored"]["requested"])
    # Declared 4-bit/FP4 route (advisory, pure int4 code-fact matrix).  This
    # never adds kernel flags by itself: task-16 owns --moe-backend and
    # --quantization-config selection, and every route stays
    # pending_verification=True until a real GPU run proves loading/kernels.
    quantization_route = None
    if qwen4_target and report.get("quantization_config") is not None:
        from .int4 import declared as declared_quantization, four_bit_route
        metadata = declared_quantization({
            "model_type": report.get("model_type"),
            "quantization_config": report.get("quantization_config"),
            "text_config": report.get("text_config")})
        gpus = execution.get("selected_gpus") or []
        capability = gpus[0].get("compute_capability") if gpus else None
        quantization_route = four_bit_route(
            metadata, capability, tensor_parallel_size=config.tensor_parallel_size)
        if ((config.kv_cache_dtype == 'auto' or config.model_identity == 'oryn') and isinstance(metadata, dict)
                and metadata.get('format') in ('INT4', 'INT4_ONLINE', 'W4A16', 'W4A4')
                and any(str(gpu.get('compute_capability')) == '8.9' for gpu in gpus)):
            problems.append('Ada INT4 preset requires Qwen4 QSA INT4 KV support, which the pinned engine does not provide')
        if (config.model_identity == 'oryn' and isinstance(metadata, dict)
                and metadata.get('bits') == 4 and metadata.get('activation_bits') == 16):
            problems.append('strict Oryn native 4-bit compute is unavailable for this W4A16 checkpoint: its activations use 16-bit arithmetic')
        if quantization_route["supported"]:
            capability_warnings.append(
                "quantization_route_pending_verification: declared %s on capability %s maps to %s "
                "(%s); advisory engine flags %s are not enabled without a real GPU run"
                % (quantization_route["format"], quantization_route["capability"],
                   quantization_route["route"], quantization_route["reason"],
                   quantization_route["engine_flags"]))
        else:
            capability_warnings.append(
                "declared_quantization_route_unavailable: %s (%s)"
                % (quantization_route["format"], quantization_route["reason"]))
    engram, engram_policy = engram_config_value(config, declared)
    # Disk offload takes precedence over cpu_offload in the upstream engine.
    # An explicitly GPU- or disk-resident table is not a resident RAM table.
    host_requirement = (None if engram_policy and engram_policy.get('storage') in ('disk', 'gpu')
                        else host_ngram_requirement(declared, hardware))
    if host_requirement is not None and host_requirement.get("below_requirement"):
        # Declared host n-gram table plus reserve; surfaced, never silently ignored.
        # Only an actual shortfall warns: an 80 GB host holding the 41 GB BF16
        # table is expected and must not raise an alarm.
        capability_warnings.append(
            "host_ram_below_ngram_table_requirement: host n-gram table declares "
            f"{host_requirement['elements']} elements as {host_requirement['embedding_dtype']} "
            f"({host_requirement['element_bytes']} bytes/element) = "
            f"{host_requirement['host_ngram_bytes']} bytes + {host_requirement['reserve_bytes']} bytes "
            f"reserve = {host_requirement['required_bytes']} bytes; detected MemAvailable "
            f"{host_requirement['available_bytes']} bytes (MemTotal {host_requirement['total_bytes']} bytes)")
    if engram_policy is not None and engram_policy.get("ignored"):
        capability_warnings.append(
            "engram_config_ignored_without_declared_ngram_layers: --engram-config is only forwarded "
            "for a target that declares PLE/n-gram layers; upstream refuses to start otherwise")
    if (declared is not None and declared.native_context and not config.auto_fit_context
            and config.max_model_len > declared.native_context):
        capability_warnings.append(
            f"max_model_len_above_profile_native_context: requested {config.max_model_len}, declared "
            f"native context {declared.native_context}; the engine may refuse or clamp it (pending_verification)")
    if qwen4_target and kv_dtype is not None and hardware.get("gpus"):
        # Reuse the recommendation's declared KV geometry and GPU budget (it
        # already uses config.max_num_seqs); no concurrency number is invented here.
        # The effective dtype (after the QSA hardware gate)
        # is what the argv mounts, so the budget warning must not estimate the
        # declared NVFP4 bytes on hardware that will run FP8 KV.
        try:
            from dataclasses import replace
            recommendation = recommend(report, hardware,
                                       replace(config, max_model_len=context_target,
                                               kv_cache_dtype=kv_dtype))
        except (TypeError, ValueError, KeyError):
            recommendation = None
        if recommendation:
            kv_bytes = recommendation.get("kv_bytes_per_token_per_sequence")
            rows = recommendation.get("gpu_recommendations") or []
            short = [row for row in rows
                     if type(row.get("estimated_context_at_requested_concurrency")) is int
                     and kv_bytes and row["estimated_context_at_requested_concurrency"] < context_target]
            if short:
                row = short[0]
                capability_warnings.append(
                    f"context_exceeds_estimated_kv_budget: {context_target} tokens at max_num_seqs="
                    f"{config.max_num_seqs} needs {kv_bytes} B/token/sequence; {row['gpu']} budget supports "
                    f"about {row['estimated_context_at_requested_concurrency']} tokens (estimate only; "
                    "increase memory or lower max_model_len/auto-fit)")
    if config.quantization_override:
        capability_warnings.append(
            "quantization_override_requires_gpu_evidence: an explicit --quantization-config is forwarded "
            "to the engine and remains pending_verification until real-checkpoint tensor evidence exists")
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
    if config.kv_cache_dtype == "nvfp4" and not qwen4_target:
        problems.append("explicit NVFP4 KV is only declared for the Qwen4 target; "
                        "other checkpoints need their own engine evidence")
    if not hardware["packages"]["vllm"]:
        problems.append("vLLM not installed")
    elif (qwen4_target and kv_dtype == 'nvfp4' and any(
            str(gpu.get('compute_capability', '')).startswith('12.')
            for gpu in execution.get('selected_gpus', []))
            and not installed_qsa_sm12_nvfp4_support(installed_engine_root())):
        problems.append('installed vLLM lacks the Qwen4 SM12x NVFP4 QSA path; install the pinned source or a compatible build')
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
                "kv_cache_dtype": kv_dtype, "mtp_enabled": config.mtp_enabled,
                "tensor_parallel_size": config.tensor_parallel_size,
                "gpu_memory_utilization": config.gpu_memory_utilization, "retention": config.retention,
                "vision_enabled": config.vision_enabled}
    expected["execution_signature"] = execution["signature"]
    engine_env = engine_environment(config, report)
    if 'VLLM_STRICT_QUANT_SCHEME' in engine_env:
        expected['quantization_engine_environment'] = {
            name: engine_env[name] for name in
            ('VLLM_STRICT_QUANT_SCHEME', 'VLLM_B12X_MOE_FP4_FORCE_A16')}
    if (kv_policy["source"] == "model_profile" or kv_policy.get("warning") or
            kv_policy.get("reason")):
        # Remember the declared default, the detected hardware and any fallback
        # or explicit-request flag, so evidence binds what was actually mounted.
        expected["kv_cache_dtype_policy"] = kv_policy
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
                                     ('vision_max_images', 'vision_max_image_bytes',
                                      'vision_max_videos', 'vision_max_video_bytes',
                                      'vision_max_total_video_bytes')}
    if cuda['applicable']:
        expected['cuda_version_policy'] = cuda
    expected["protocol"] = resolve_protocol(config)
    expected["mtp_plan"] = mtp
    if host_requirement is not None:
        expected["host_ngram_requirement"] = host_requirement
    if engram is not None:
        expected["engram_config"] = engram
    if engram_policy is not None:
        expected["engram_config_policy"] = engram_policy
    if config.quantization_override:
        expected["quantization_override"] = dict(config.quantization_override)
    if quantization_route is not None:
        expected["quantization_route"] = quantization_route
    if execution.get("moe_backend"):
        expected["moe_backend_policy"] = execution["moe_backend"]
    expected["context_target"] = {"tokens": context_target, "auto_fit": config.auto_fit_context,
                                  "ceiling_tokens": NATIVE_CONTEXT_CEILING}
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
    if kv_dtype not in (None, "auto"):
        checks += ["kv_scale_quality"]
    if memory_kv_enabled(config):
        checks += ["cache_salt_isolation", "idle_prefix_reset", "state_cache_coverage"]
    if config.vision_enabled:
        checks += ["vision_weights_and_input"]
    if config.quantization_override:
        checks += ["quantization_override_quality"]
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
    warnings = evidence_problems if config.verification_mode == "standard" else []
    requested_kv = kv_policy.get("requested")
    if kv_dtype is not None and kv_policy.get("reason"):
        # Capability fallbacks are reported, never silently applied to evidence.
        if kv_policy.get("reason") == "qwen4_qsa_rejects_fp8_e5m2":
            message = ("KV cache dtype fp8_e5m2 is not accepted by Qwen4 QSA; the argv "
                       "would mount fp8 instead. Set a supported dtype before startup "
                       "(pending_verification)")
        elif kv_dtype != requested_kv:
            message = ("KV cache dtype fell back from %s to %s: %s (NVFP4 KV is "
                       "engine-supported there but Oryn's default selects it only on "
                       "Blackwell; pending_verification)"
                       % (requested_kv, kv_dtype, kv_policy["reason"]))
        elif kv_policy.get("engine_supported") is not False:
            message = ("KV cache dtype %s remains the explicit request: %s; the pinned "
                       "QSA gate accepts it on the detected geometry, but Oryn's default "
                       "selects NVFP4 only on the SM100 family (pending_verification)"
                       % (kv_dtype, kv_policy["reason"]))
        else:
            # Unsupported geometry is a blocking problem, not a warning.
            message = None
        if message:
            warnings = list(warnings) + [message]
        if kv_policy.get("note"):
            warnings = warnings + [kv_policy["note"]]
    elif kv_policy.get("warning"):
        warnings = list(warnings) + [
            "KV cache dtype %s is an explicit request outside the SM100 family default (%s); "
            "the pinned QSA gate accepts it on the detected geometry, but runtime behavior is "
            "pending_verification" % (kv_dtype, kv_policy["warning"])]
        if kv_policy.get("note"):
            warnings = warnings + [kv_policy["note"]]
    warnings = list(warnings) + capability_warnings
    return {"ready": not problems, "problems": problems, "warnings": warnings,
            "verification_status": "unverified" if evidence_problems else "evidence_matched_not_independently_verified",
            "expected_environment": expected,
            "command": command(config, report, execution), "hardware": hardware, "execution": execution,
            "cuda_version_policy": cuda, "native_fp4": native_fp4, "service_configuration": service_configuration,
            "quantization_route": quantization_route,
            "context_plan": {'target_tokens': context_target, 'max_model_len': config.max_model_len,
                             'model_reported_tokens': text_limit,
                             'mode': 'vllm_kv_auto_fit' if config.auto_fit_context else 'fixed',
                             # -1 argv auto-fit; the declaration only records that the
                             # upstream recipe allows it, it is not an argv token.
                             'engine_auto_fit_allowed': bool(declared is not None and declared.engine is not None
                                                             and declared.engine.max_model_len_auto),
                             'native_context_tokens': declared.native_context if declared is not None else None,
                             'ceiling_tokens': NATIVE_CONTEXT_CEILING,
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
        # Explicit child environment: the supervisor inherits it and hands it to
        # the backend. The parent process is never mutated.
        environment = {**os.environ, **engine_environment(config)}
        child = subprocess.Popen([sys.executable, "-m", "budian.worker", str(Path(config_path).resolve())],
                                 env=environment,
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

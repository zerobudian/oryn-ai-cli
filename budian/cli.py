import argparse
import asyncio
import fcntl
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import stat
import sys

from .config import CONTEXT_LIMIT, Config, load
from .hardware import detect, recommend
from .model import audit_adapter, inspect_model, native_loading
from .repository import fetch
from .runtime import (preflight, start, status, stop, claim_service, release_service,
                      engine_environment, installed_engine_root, model_profile as runtime_profile)
from .optimization import resolve, tuning_grid
from .decision_models import download as download_decision
from .conversion import template, convert, adapter_fingerprint
from .speculation import plan as speculation_plan, installed_support
from .host_kv import plan as host_kv_plan
from .cuda_compat import plan as cuda_plan, native_fp4_readiness, toolkit
from .backends import selected, plan as backend_plan
from . import model_profile as model_profiles


def serve(args):
    path = Path(args.config).resolve()
    fresh = not path.exists()
    if fresh:
        path.parent.mkdir(parents=True, exist_ok=True)
        initial = Config()
        # Persist fresh vLLM defaults before any fetch or preflight can fail.
        # Otherwise the retry sees an existing file and silently falls back to
        # the dataclass's legacy fixed 32K context instead of adaptive 384K.
        requested_backend = args.backend or initial.inference_backend
        initial.inference_backend = requested_backend
        if selected(initial) == 'vllm':
            initial.max_model_len, initial.auto_fit_context = CONTEXT_LIMIT, True
        initial.inference_backend = 'auto'
        initial.save(path)
    config = load(path)
    for argument, field in (("host", "host"), ("port", "port"), ("backend_port", "backend_port"),
                            ("served_model_name", "served_model_name"), ("dtype", "activation_dtype"),
                            ("max_model_len", "max_model_len"), ("max_num_seqs", "max_num_seqs"),
                            ("tensor_parallel_size", "tensor_parallel_size"), ("kv_cache_dtype", "kv_cache_dtype"),
                            ("indexer_kv_dtype", "indexer_kv_dtype"),
                            ("gpu_memory_utilization", "gpu_memory_utilization"), ("retention", "retention"),
                            ("api_compatibility", "api_compatibility"), ("verification_mode", "verification_mode"),
                            ("performance_profile", "performance_profile"), ("safety_backend", "safety_backend"),
                            ("attention_backend", "attention_backend"),
                            ("backend", "inference_backend"), ("mode", "serving_mode")):
        value = getattr(args, argument)
        if value is not None:
            setattr(config, field, value)
    if fresh and selected(config) == 'mlx':
        if args.max_num_seqs is None:
            config.max_num_seqs = 1
        if args.dtype is None:
            config.activation_dtype = 'auto'
        config.enable_auto_tool_choice = False
    for name in ("tool_call_parser", "reasoning_parser", "enable_auto_tool_choice", "rtx_architecture_optimization", "cudagraph_capture_sizes", "enforce_eager", "max_num_batched_tokens", "chunked_prefill", "vision_enabled", "mtp_enabled", "mtp_draft_tokens", "mtp_index_share", "mtp_adaptive_verification", "mtp_profile_context_len", "mtp_nonblocking_confidence_copy", "mtp_cpu_cost_optimization", "trust_remote_code", "disable_flashinfer_autotune", "vllm_rust_frontend", "kv_retention_enabled", "adaptive_admission", "admission_max_concurrency", "admission_queue_size", "admission_queue_timeout_seconds", "admission_token_budget", "admission_long_prompt_tokens", "admission_long_concurrency"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    if args.engram_config is not None:
        try:
            config.engram_config = json.loads(args.engram_config)
        except ValueError:
            raise ValueError("--engram-config must be a JSON object") from None
    for argument, field in (("modelscope_repo", "modelscope_repo_id"), ("modelscope_revision", "modelscope_revision")):
        if getattr(args, argument) is not None:
            setattr(config.repository, field, getattr(args, argument))
    model = args.model_option or args.model
    if model:
        # An explicit replacement is custom unless the operator identifies it
        # as Oryn in the same invocation; do not carry an old identity forward.
        if args.model_identity is None:
            config.model_identity = 'custom'
        local = Path(model).expanduser()
        provider = args.provider or ("local" if local.is_dir() or model.startswith(("/", ".", "~")) else
                                     ("modelscope" if model.startswith("https://modelscope.cn/") else "auto"))
        config.repository.provider = provider
        if provider == "local":
            config.repository.path = str(local.resolve())
        else:
            from .repository import repo_id
            identifier = repo_id(model, "huggingface" if provider == "auto" else provider)
            # A different primary source must not inherit another model's pin,
            # checksums or mirror. Explicitly supplied mirror flags remain valid.
            if config.repository.repo_id != identifier:
                config.repository.revision = ""
                config.repository.checksums = {}
                if args.modelscope_repo is None:
                    config.repository.modelscope_repo_id = ""
                    config.repository.modelscope_revision = ""
                    config.repository.modelscope_checksums = {}
            config.repository.repo_id = identifier
            if args.revision is not None:
                config.repository.revision = args.revision
            config.repository.path = fetch(config)["path"]
        if args.served_model_name is None:
            config.served_model_name = model
    elif args.revision:
        raise ValueError("--revision requires a model argument")
    elif not config.repository.path and config.repository.provider != "local":
        config.repository.path = fetch(config)["path"]
    if args.auto_fit_context is not None:
        config.auto_fit_context = args.auto_fit_context
    elif args.max_model_len is not None:
        config.auto_fit_context = False
    elif fresh and selected(config) == 'vllm':
        config.auto_fit_context = True
    if fresh and args.max_model_len is None:
        limit = inspect_model(config.repository.path)["text_config"].get("max_position_embeddings")
        if type(limit) is int and limit > 0:
            target = CONTEXT_LIMIT
            if not config.auto_fit_context:
                target = config.max_model_len
            config.max_model_len = min(target, limit)
    if args.api_key:
        os.environ[config.api_key_env] = args.api_key
    if args.system_prompt_enabled is not None:
        config.system_prompt_enabled = args.system_prompt_enabled
    if args.model_identity is not None:
        config.model_identity = args.model_identity
    config.validate()
    result = preflight(config)
    if not result["ready"]:
        output(result)
        raise ValueError("preflight failed; resolve the reported dependency/model/hardware problems")
    # `serve` runs the worker in this process, and the worker builds the backend
    # child environment from it. Bind the declared engine variables here, with
    # an inherited explicit value taking precedence; this process ends with the
    # service, so the caller's shell environment is not changed.
    for name, value in engine_environment(config).items():
        os.environ.setdefault(name, value)
    state = Path(config.state_dir)
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not os.environ.get(config.api_key_env):
        key_path = state / "api-key"
        # Create once with owner-only permissions; never follow a symlink.
        fd = os.open(key_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError("API key path must be a regular file")
        with os.fdopen(fd, "r+") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            os.fchmod(f.fileno(), 0o600)
            key = f.read().strip()
            if not key:
                key = secrets.token_urlsafe(32)
                f.write(key + "\n")
            os.environ[config.api_key_env] = key
        output({"api_key_file": str(key_path), "note": "Use this local key as the OpenAI client api_key; it is not printed or stored in the config."})
    # Claim before saving overrides. A duplicate foreground CLI must not
    # rewrite the configuration of a supervisor that is already serving.
    claim_service(config)
    try:
        config.save(path)
        output({"config": str(path), "listen": f"{config.host}:{config.port}", "verification": result["verification_status"],
                "warnings": result["warnings"], "api_compatibility": config.api_compatibility,
                "context_target": config.max_model_len, "auto_fit_context": config.auto_fit_context})
        from .worker import run
        asyncio.run(run(str(path)))
    finally:
        release_service(config)


def output(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def profile_report(config):
    """Declared model profile plus installed-engine support; no weights required."""
    repository = {"repo_id": config.repository.repo_id, "path": config.repository.path}
    profile = runtime_profile(config)
    if profile is None:
        return {"status": "pending_model_configuration",
                "configured": bool(config.repository.repo_id or config.repository.path),
                "repository": repository, "profile": None, "engine_support": None,
                "note": "no declared model profile; set repository.repo_id to a declared target "
                        "or point repository.path at a checkpoint containing config.json"}
    notes = []
    try:
        description = model_profiles.describe(profile)
    except (ValueError, TypeError) as e:
        description = {**profile.as_dict(), "geometry_unavailable": str(e)}
        notes.append(f"geometry unavailable: {e}")
    source = "declared_target" if (config.repository.repo_id and
                                   config.repository.repo_id == profile.repo_id) else "local_checkpoint"
    engine = profile.engine
    if engine is None:
        engine_support = None
        notes.append("profile declares no engine requirement")
    else:
        root = installed_engine_root()
        if root is None:
            engine_support = {"provides_support": False, "reason": "engine_root_unavailable",
                              "required_commit": engine.required_engine_commit,
                              "required_image": engine.required_engine_image,
                              "engine_state": engine.engine_state}
            notes.append("vLLM is not installed here; install the required engine image before serving")
        else:
            engine_support = model_profiles.engine_support(profile, root)
    return {"status": "declared_profile", "configured": True, "repository": repository,
            "profile": description, "profile_source": source, "engine_support": engine_support,
            "notes": notes}


def main():
    invoked = Path(sys.argv[0]).name
    parser = argparse.ArgumentParser(prog=invoked if invoked in {"oryn", "budian"} else "oryn",
                                     description="Oryn AI CLI — a Budian project, vLLM/CUDA and Apple MLX")
    parser.add_argument("--config", default="budian.json")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("init")
    sub.add_parser("gpu")
    sub.add_parser('dashboard', help='run the directly accessible local read-only monitoring panel')
    sub.add_parser('backend-plan')
    sub.add_parser('service-plan', help='show resolved startup settings without loading model weights')
    sub.add_parser('profile', help='show the declared model profile and installed engine support without loading weights')
    sub.add_parser('admission-plan', help='show bounded adaptive admission policy without loading weights')
    recover = sub.add_parser('restore-ready-config', help='write last-ready configuration to a new file; does not restart')
    recover.add_argument('--output', required=True)
    unit = sub.add_parser('systemd-unit', help='write a user-service unit for process recovery; does not install or start it')
    unit.add_argument('--output', required=True)
    unit.add_argument('--environment-file', help='existing systemd EnvironmentFile for a custom API key, if required')
    install = sub.add_parser('service-install', help='install and enable a new systemd user service')
    install.add_argument('--name', default='oryn.service')
    install.add_argument('--environment-file')
    install.add_argument('--start', action='store_true')
    for action in ('release-stage', 'release-activate', 'release-rollback', 'release-status'):
        release = sub.add_parser(action)
        release.add_argument('--deployment-root', required=True)
        if action == 'release-stage':
            release.add_argument('--python', required=True)
            release.add_argument('--candidate-config', required=True)
            release.add_argument('--name')
        elif action == 'release-activate':
            release.add_argument('release')
        if action in {'release-activate', 'release-rollback'}:
            release.add_argument('--timeout', type=float, default=600)
    sub.add_parser("cuda-plan", help="check SM120 CUDA runtime policy without loading a model")
    sub.add_parser("download")
    sub.add_parser("safety-download")
    sub.add_parser("optimization-plan")
    sub.add_parser("mtp-plan", help="show native MTP verification configuration without loading a GPU")
    sub.add_parser('host-kv-plan', help='plan RAM/cgroup/shm-bounded native CPU KV pool')
    sub.add_parser("tuning-grid")
    cfg = sub.add_parser("config", help="show or update validated configuration")
    cfg_sub = cfg.add_subparsers(dest="config_action", required=True)
    cfg_sub.add_parser("show")
    setter = cfg_sub.add_parser("set")
    setter.add_argument("key", help="configuration key, e.g. retention or repository.repo_id")
    setter.add_argument("value", help="JSON scalar or literal string")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--full-hash", action="store_true")
    inspect.add_argument("--output")
    adapter = sub.add_parser("inspect-adapter")
    adapter.add_argument("--path", required=True)
    adapter.add_argument("--output", required=True)
    recipe = sub.add_parser("conversion-template", help="write a complete tensor recipe bound to actual input hashes")
    recipe.add_argument("--adapter", action="append", default=[])
    recipe.add_argument("--output", required=True)
    conversion = sub.add_parser("convert", help="merge explicit LoRA mappings and write BF16/MX checkpoint atomically")
    conversion.add_argument("--recipe", required=True)
    conversion.add_argument("--adapter", action="append", default=[])
    conversion.add_argument("--output", required=True)
    sub.add_parser("recommend")
    sub.add_parser("preflight")
    sub.add_parser("start")
    sub.add_parser("stop")
    sub.add_parser("status")
    server = sub.add_parser("serve", help="vLLM-style foreground serving; config is created automatically")
    server.add_argument("model", nargs="?")
    server.add_argument("--config", default=argparse.SUPPRESS)
    server.add_argument("--model", dest="model_option")
    server.add_argument("--provider", choices=["auto", "local", "huggingface", "modelscope"])
    server.add_argument("--revision")
    server.add_argument("--modelscope-repo", help="explicit MC mirror for automatic HF fallback")
    server.add_argument("--modelscope-revision", help="MC revision; its checksum manifest must also be configured")
    server.add_argument("--host")
    server.add_argument('--backend', choices=['auto', 'vllm', 'mlx'])
    server.add_argument('--mode', choices=['standard', 'ultra'])
    server.add_argument('--model-identity', choices=['oryn', 'custom'], default=None,
                        help='identify Oryn weights explicitly; custom models receive no Oryn injection')
    server.add_argument('--system-prompt', dest='system_prompt_enabled', action=argparse.BooleanOptionalAction,
                        default=None, help='enable or disable the server constitutional injection')
    server.add_argument('--enable-vision', dest='vision_enabled', action=argparse.BooleanOptionalAction, default=None)
    server.add_argument("--port", type=int)
    server.add_argument("--backend-port", type=int)
    server.add_argument("--served-model-name")
    server.add_argument("--dtype", choices=["auto", "bfloat16", "half", "float32"])
    server.add_argument("--max-model-len", type=int)
    server.add_argument('--auto-fit-context', action=argparse.BooleanOptionalAction, default=None,
                        help='let vLLM size KV for the longest context that fits; max-model-len is a ceiling')
    server.add_argument("--max-num-seqs", type=int)
    server.add_argument('--adaptive-admission', action=argparse.BooleanOptionalAction, default=None)
    server.add_argument('--admission-queue-size', type=int)
    server.add_argument('--admission-max-concurrency', type=int)
    server.add_argument('--admission-queue-timeout-seconds', type=float)
    server.add_argument('--admission-token-budget', type=int)
    server.add_argument('--admission-long-prompt-tokens', type=int)
    server.add_argument('--admission-long-concurrency', type=int)
    server.add_argument("--tensor-parallel-size", "-tp", type=int)
    server.add_argument("--gpu-memory-utilization", type=float)
    server.add_argument("--kv-cache-dtype", help="auto, bfloat16, fp8, fp8_e4m3, fp8_e5m2, or a target-declared NVFP4 default")
    server.add_argument("--indexer-kv-dtype", help="sparse-indexer cache dtype for declared targets, e.g. fp8")
    server.add_argument("--engram-config", help='JSON object for --engram-config, e.g. \'{"cpu_offload": true}\'; '
                                                'defaults to explicit host offload for declared PLE/Engram targets')
    server.add_argument('--trust-remote-code', action=argparse.BooleanOptionalAction, default=None,
                        help='force the target recipe tokenizer/code loading on or off')
    server.add_argument('--disable-flashinfer-autotune', action=argparse.BooleanOptionalAction, default=None,
                        help='skip FlashInfer autotuning for a faster start (target recipe default unless overridden)')
    server.add_argument('--vllm-rust-frontend', action=argparse.BooleanOptionalAction, default=None,
                        help='select the vLLM Rust frontend for the backend subprocess')
    server.add_argument('--mtp-index-share', action=argparse.BooleanOptionalAction, default=None,
                        help='share the sparse indexer across MTP iterations (target recipe default unless overridden)')
    server.add_argument("--api-key")
    server.add_argument("--retention", choices=["zdr", "data_retention", "kv", "logs_and_kv"])
    server.add_argument('--kv-retention', dest='kv_retention_enabled', action=argparse.BooleanOptionalAction, default=None)
    server.add_argument("--api-compatibility", choices=["compatible", "strict"])
    server.add_argument("--verification-mode", choices=["standard", "verified"])
    server.add_argument("--performance-profile", choices=["auto", "portable", "ada", "blackwell_sm100", "blackwell_sm120"])
    server.add_argument("--safety-backend", choices=["disabled", "decider_08"])
    server.add_argument("--enable-mtp", dest="mtp_enabled", action=argparse.BooleanOptionalAction, default=None)
    server.add_argument("--mtp-draft-tokens", type=int)
    server.add_argument("--enable-adaptive-verification", dest="mtp_adaptive_verification", action=argparse.BooleanOptionalAction, default=None)
    server.add_argument('--mtp-nonblocking-confidence-copy', action=argparse.BooleanOptionalAction, default=None)
    server.add_argument('--mtp-cpu-cost-optimization', action=argparse.BooleanOptionalAction, default=None)
    server.add_argument("--mtp-profile-context-len", type=int)
    server.add_argument("--tool-call-parser")
    server.add_argument("--reasoning-parser")
    server.add_argument("--enable-auto-tool-choice", action=argparse.BooleanOptionalAction, default=None)
    server.add_argument("--rtx-architecture-optimization", action=argparse.BooleanOptionalAction, default=None)
    server.add_argument("--cudagraph-capture-sizes", nargs="+", type=int)
    server.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=None)
    server.add_argument("--max-num-batched-tokens", type=int)
    server.add_argument("--attention-backend", help="vLLM attention backend name, e.g. TRITON_ATTN; recorded in the execution plan")
    server.add_argument("--enable-chunked-prefill", dest="chunked_prefill", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    try:
        if args.action == "init":
            if Path(args.config).exists():
                raise ValueError("config already exists")
            config = Config()
            if selected(config) == 'mlx':
                config.max_num_seqs, config.activation_dtype, config.enable_auto_tool_choice = 1, 'auto', False
            else:
                config.max_model_len, config.auto_fit_context = CONTEXT_LIMIT, True
            config.save(args.config)
            output({"config": args.config, "repository": "", "note": "model training is not complete; URL/Repo ID not configured"})
            return
        if args.action == "gpu":
            if selected(Config()) == 'mlx':
                from .apple import detect as detect_apple
                output(detect_apple())
            else:
                output(detect())
            return
        if args.action == "serve":
            serve(args)
            return
        if args.action.startswith('release-'):
            from .deployment import activate, read_json, stage
            root = Path(args.deployment_root).absolute()
            if args.action == 'release-stage':
                output(stage(args.candidate_config, root, args.python, args.name))
            elif args.action == 'release-status':
                state = read_json(root / 'state.json')
                output({'active': state['active'], 'previous': state['previous'],
                        'pending': state['pending'],
                        'releases': sorted(p.name for p in (root / 'releases').iterdir() if p.is_dir())})
            else:
                rollback = args.action == 'release-rollback'
                name = read_json(root / 'state.json')['previous'] if rollback else args.release
                if name is None:
                    raise ValueError('no previous release is available')
                result = activate(root, name, args.timeout, check_current=not rollback)
                output(result)
                if result['status'] != 'committed':
                    sys.exit(2)
            return
        if args.action == 'profile' and not Path(args.config).exists():
            # Inspecting a target must not require an existing configuration.
            output(profile_report(Config()))
            return
        config = load(args.config)
        if args.action == 'profile':
            output(profile_report(config))
            return
        if args.action == 'service-plan':
            from .service_profile import profile
            output(profile(config))
            return
        if args.action == 'dashboard':
            from .dashboard import main as dashboard_main
            dashboard_main(args.config)
            return
        if args.action == 'admission-plan':
            from .admission import policy
            output(policy(config))
            return
        if args.action == 'restore-ready-config':
            from .recovery import restore
            output(restore(config, args.output))
            return
        if args.action == 'systemd-unit':
            from .systemd_unit import create
            output(create(args.config, args.output, args.environment_file))
            return
        if args.action == 'service-install':
            from .systemd_unit import install
            output(install(args.config, args.name, args.environment_file, start=args.start))
            return
        if args.action == "config":
            if args.config_action == "set":
                parts = args.key.split(".")
                obj = config.repository if len(parts) == 2 and parts[0] == "repository" else config
                if len(parts) > 2 or (len(parts) == 2 and parts[0] != "repository") or parts[-1] not in obj.__dataclass_fields__:
                    raise ValueError("unknown configuration key")
                if parts[-1] == "repository":
                    raise ValueError("set individual repository fields")
                try:
                    value = json.loads(args.value)
                except ValueError:
                    value = args.value
                changed = getattr(obj, parts[-1]) != value
                setattr(obj, parts[-1], value)
                if obj is config.repository and changed:
                    field = parts[-1]
                    if field in {'path', 'repo_id', 'revision', 'provider', 'modelscope_repo_id', 'modelscope_revision'}:
                        config.model_identity = 'custom'
                    if field == "repo_id":
                        # A newly selected remote model must not silently serve
                        # the old downloaded directory or inherit its provenance.
                        obj.revision = ""
                        obj.checksums = {}
                        obj.modelscope_repo_id = ""
                        obj.modelscope_revision = ""
                        obj.modelscope_checksums = {}
                    elif field == "modelscope_repo_id":
                        obj.modelscope_revision = ""
                        obj.modelscope_checksums = {}
                    if obj.provider != "local" and (field in {"repo_id", "revision", "modelscope_repo_id", "modelscope_revision",
                                                             "checksums", "modelscope_checksums", "provider"}):
                        obj.path = ""
                config.validate()
                config.save(args.config)
            output(asdict(config))
        elif args.action == 'backend-plan':
            output(backend_plan(config))
        elif args.action == "cuda-plan":
            if selected(config) == 'mlx':
                output({'backend': 'mlx', 'status': 'not_applicable', 'note': 'Metal does not use the CUDA version policy'})
                return
            hardware = detect()
            report = cuda_plan(config, hardware)
            native = native_loading(config.repository.path)
            report['native_fp4'] = native_fp4_readiness(native, hardware, toolkit(), config.attention_backend)
            output(report)
            if report['problems'] or report['native_fp4']['problems']:
                sys.exit(2)
        elif args.action == "inspect":
            report = inspect_model(config.repository.path, args.full_hash)
            if args.output:
                Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False))
                output({"report": args.output, "tensors": len(report["tensors"])})
            else:
                output(report)
        elif args.action == "inspect-adapter":
            report = audit_adapter(config.repository.path, args.path)
            Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False))
            output({"report": args.output})
        elif args.action == "conversion-template":
            report = template(config.repository.path)
            report["adapter_fingerprints"] = [adapter_fingerprint(p) for p in args.adapter]
            with Path(args.output).open("x") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            output({"recipe": args.output})
        elif args.action == "convert":
            recipe = json.loads(Path(args.recipe).read_text())
            output(convert(config.repository.path, recipe, args.output, args.adapter))
        elif args.action == "recommend":
            if selected(config) == 'mlx':
                from .apple import preflight as apple_preflight
                output(apple_preflight(config))
            else:
                output(recommend(inspect_model(config.repository.path), detect(), config))
        elif args.action == "download":
            result = fetch(config)
            config.repository.path = result["path"]
            config.save(args.config)
            output(result)
        elif args.action == "safety-download":
            output(download_decision(config))
        elif args.action == "optimization-plan":
            output(backend_plan(config) if selected(config) == 'mlx' else resolve(config, detect()))
        elif args.action == "mtp-plan":
            if selected(config) == 'mlx':
                output({'backend': 'mlx', 'mode': 'unavailable', 'note': 'native MTP is unavailable on the first Apple backend'})
                return
            output({**speculation_plan(config), "installed_source_support": installed_support(), "gpu_verified": False})
        elif args.action == 'host-kv-plan':
            output({'backend': 'mlx', 'enabled': False, 'note': 'unified memory; retained KV is unavailable in this release'} if selected(config) == 'mlx' else host_kv_plan(config))
        elif args.action == "tuning-grid":
            output({'backend': 'mlx', 'status': 'unavailable', 'note': 'CUDA tuning grid does not apply to Metal'} if selected(config) == 'mlx' else tuning_grid(config, detect()))
        elif args.action == "preflight":
            result = preflight(config)
            output(result)
            if not result["ready"]:
                sys.exit(2)
        elif args.action == "start":
            output(start(config, args.config))
        elif args.action == "stop":
            output(stop(config))
        elif args.action == "status":
            output(status(config))
    except (OSError, ValueError, TypeError, KeyError, ImportError, RecursionError) as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

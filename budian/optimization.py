"""Opt-in scheduler policies; vLLM retains authority over actual kernel dispatch."""
import hashlib
import json
from .rtx_policy import defaults as rtx_defaults, eligible


def selected_devices(hardware):
    """Never target physical GPU 0 when CUDA_VISIBLE_DEVICES maps another GPU."""
    gpus = hardware.get("gpus", [])
    visible = hardware.get("cuda_visible_devices")
    if visible is None:
        return gpus
    if not visible or visible == "-1":
        return []
    picked = []
    for item in visible.split(","):
        token = item.strip()
        matches = [g for g in gpus if str(g["index"]) == token] if token.isdigit() else [g for g in gpus if g.get("uuid", "").startswith(token) and token.startswith("GPU-")]
        if len(matches) != 1 or matches[0] in picked:
            return []  # MIG/unknown remaps require a runtime-aware probe, never a guessed device.
        picked.append(matches[0])
    return picked


def architecture(gpu):
    capability = str(gpu.get("compute_capability", ""))
    if capability == "8.9":
        return "ada"
    if capability in {"10.0", "10.1", "10.3"}:
        return "blackwell_sm100"
    if capability in {"12.0", "12.1"}:
        return "blackwell_sm120"
    return "portable"


def resolve(config, hardware):
    visible = selected_devices(hardware)
    devices = visible[:config.tensor_parallel_size]
    families = {architecture(g) for g in devices}
    automatic = next(iter(families)) if len(families) == 1 and len(devices) == config.tensor_parallel_size else "portable"
    requested = config.performance_profile
    profile = automatic if requested == "auto" else requested
    int4 = None
    if requested == 'auto' and profile == 'ada':
        from .int4 import checkpoint
        int4 = checkpoint(config.repository.path)
        if int4 is None:
            profile = 'portable'
    problems = []
    if requested not in {"auto", "portable"} and automatic != requested:
        problems.append("requested architecture profile does not match every selected GPU")
    options = {}
    if profile != "portable" and not problems:
        # Initial search points, not benchmark winners. Total capacity makes them stable across requests.
        total = min(g["total_mib"] for g in devices) if devices else 0
        budget = 2048 if profile == "ada" and total <= 20 * 1024 else 4096
        if total >= 64 * 1024 and profile.startswith("blackwell"):
            budget = 8192
        options = {"chunked_prefill": True, "max_num_batched_tokens": max(budget, config.max_num_seqs)}
        if config.rtx_architecture_optimization and eligible(devices):
            options.update(rtx_defaults(config, devices))
    for name in ("chunked_prefill", "max_num_batched_tokens", "enforce_eager", "cudagraph_capture_sizes"):
        if getattr(config, name) is not None:
            options[name] = getattr(config, name)
    if options.get("enforce_eager") is True:
        options.pop("cudagraph_capture_sizes", None)
    if config.attention_backend:
        options["attention_backend"] = config.attention_backend
    if config.moe_backend != "auto":
        options["moe_backend"] = config.moe_backend
    batch = options.get("max_num_batched_tokens")
    if batch is not None and batch < config.max_num_seqs:
        problems.append("token batch must cover at least one token per sequence")
    if batch is not None and options.get("chunked_prefill") is False and batch < config.max_model_len:
        problems.append("unchunked prefill requires token batch >= max_model_len")
    if config.activation_dtype == "bfloat16" and any(str(g["compute_capability"]).split(".")[0].isdigit() and int(str(g["compute_capability"]).split(".")[0]) < 8 for g in devices):
        problems.append("BF16 activation requires a compatible GPU; select half/auto with a compatible checkpoint")
    signature = {"profile": profile, "options": options, "activation_dtype": config.activation_dtype}
    if int4 is not None:
        signature['int4_checkpoint'] = int4
    if profile != "portable" and config.rtx_architecture_optimization and eligible(devices):
        signature["rtx_kernel_policy"] = "sm89_marlin_sm120_native_v1"
    return {**signature, "signature": hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest(),
            "problems": problems, "selected_gpus": devices,
            "status": "unmeasured_candidate" if profile != "portable" else "upstream_defaults",
            "kernel_dispatch": ("rtx_gated_upstream_kernels" if "rtx_kernel_policy" in signature else "upstream_auto") if config.moe_backend == "auto" else "explicit_override_requires_validation",
            "note": "No weight conversion, activation quantization or native MX capability is implied by scheduler settings"}


def tuning_grid(config, hardware):
    plan = resolve(config, hardware)
    base = {"performance_profile": "portable", "activation_dtype": config.activation_dtype,
            "chunked_prefill": None, "max_num_batched_tokens": None, "enforce_eager": None,
            "attention_backend": None, "moe_backend": "auto"}
    # Eager explicitly suppresses automatic AV. The candidate grid may remove
    # eager to compare graph configurations; do not silently turn MTP on.
    if config.mtp_enabled is None and config.enforce_eager is True and config.mtp_adaptive_verification:
        base['mtp_enabled'] = False
    if "rtx_kernel_policy" in plan:
        base["cudagraph_capture_sizes"] = None
    variants = [{"id": "upstream-baseline", "settings": base}]
    if plan["profile"] != "portable" and not plan["problems"]:
        variants += [{"id": f"{plan['profile']}-batch-{n}", "settings": {**base, "performance_profile": plan["profile"],
                     "chunked_prefill": True, "max_num_batched_tokens": n}} for n in (2048, 4096, 8192)]
        # Native adaptive verification needs CUDA graphs. Do not generate a
        # candidate that fails config validation or silently changes MTP mode.
        from .speculation import enabled
        if not (enabled(config) and config.mtp_adaptive_verification):
            variants.append({"id": "eager-control", "settings": {**base, "enforce_eager": True}})
    return {"status": "requires_real_runs", "profile": plan["profile"], "candidates": variants,
            "acceptance": "identical weights/tokenizer/KV/MTP/context/concurrency; quality pass and no errors; compare TTFT/TPOT/throughput/VRAM with baseline before adoption"}

"""Real local vLLM load/forward audit. A successful smoke run is not a quality or throughput verdict."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import resource
import time

# Validate this checkout even when an older distribution is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from budian.config import load
from budian.hardware import detect
from budian.model import inspect_model, native_loading
from budian.optimization import resolve
from budian.rtx_policy import runtime_environment
from budian.speculation import plan as speculation_plan
from budian.host_kv import plan as host_kv_plan, gpu_utilization
from budian.cuda_compat import plan as cuda_plan
from budian.upstream_patches import policy as patch_policy
from budian.backends import selected
from budian.av_cpu import environment as cpu_cost_environment


def engine_environment(config, plan):
    result = dict(VLLM_NO_USAGE_STATS='1', HF_HUB_DISABLE_TELEMETRY='1', VLLM_LOGGING_LEVEL='ERROR')
    result.update(runtime_environment(config, plan))
    result.update(speculation_plan(config)['environment'])
    result.update(cpu_cost_environment(config, plan))
    result['ORYN_MTP_NONBLOCKING_D2H'] = '1' if config.mtp_nonblocking_confidence_copy else '0'
    return result


def audit_model(model):
    result = []
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if method is None:
            continue
        cls = type(method)
        kernels = {}
        for key in ("kernel", "moe_kernel", "experts", "experts_cls", "fused_experts", "fp8_backend", "mxfp4_backend"):
            value = getattr(method, key, None)
            if value is not None:
                kernels[key] = value.__module__ + "." + value.__name__ if isinstance(value, type) else type(value).__module__ + "." + type(value).__name__
        result.append({"module": name, "quant_method": cls.__module__ + "." + cls.__name__, "exposed_implementations": kernels,
                       "local_parameters": {n: {"shape": list(p.shape), "dtype": str(p.dtype)} for n, p in module.named_parameters(recurse=False)}})
        selection = getattr(method, "budian_architecture_selection", None)
        if selection is not None:
            result[-1]["architecture_selection"] = selection
    return result


def memory(worker):
    import torch
    device = torch.cuda.current_device()
    return {"device": device, "allocated_bytes": torch.cuda.memory_allocated(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def engine_kwargs(config, plan):
    """Match serving-engine settings; this does not run or validate CUDA kernels."""
    config.validate()
    host = host_kv_plan(config)
    if plan["problems"]:
        raise ValueError("incompatible execution profile")
    kwargs = {"model": config.repository.path, "dtype": config.activation_dtype,
              "max_model_len": config.max_model_len, "max_num_seqs": config.max_num_seqs,
              "tensor_parallel_size": config.tensor_parallel_size,
              "gpu_memory_utilization": gpu_utilization(config, plan.get('selected_gpus', [])),
              # Config validation restricts explicit BF16 KV to BF16 activation.
              "kv_cache_dtype": "auto" if config.kv_cache_dtype == "bfloat16" else config.kv_cache_dtype,
              "enable_prefix_caching": config.kv_retention_enabled, "disable_log_stats": True}
    rename = {"chunked_prefill": "enable_chunked_prefill"}
    kwargs.update({rename.get(k, k): v for k, v in plan["options"].items()})
    kwargs.update(host['engine_options'])
    if config.vision_enabled:
        kwargs["mm_processor_cache_gb"] = 0
        kwargs['limit_mm_per_prompt'] = {'image': config.vision_max_images,
                                         'video': config.vision_max_videos}
    mtp = speculation_plan(config)
    if mtp['mode'] != 'disabled':
        kwargs["speculative_config"] = mtp["speculative_config"]
        kwargs.update(mtp["engine_options"])
    return kwargs


def acceptance_prompts(path, tokenizer, config, output_tokens):
    """This harness audits text prompts; image processing needs a separate test."""
    if type(output_tokens) is not int or not 1 <= output_tokens <= config.max_output_tokens:
        raise ValueError("output token budget must be positive and within max_output_tokens")
    prompts = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or type(row.get("input_tokens")) is not int or row["input_tokens"] < 1 or not isinstance(row.get("messages"), list) or not row["messages"]:
            raise ValueError("case must provide messages and a positive integer input_tokens")
        for message in row["messages"]:
            if not isinstance(message, dict):
                raise ValueError("case messages must be objects")
            content = message.get("content")
            if isinstance(content, list) and any(not isinstance(part, dict) or part.get("type") != "text" for part in content):
                raise ValueError("this smoke corpus accepts text only; image inputs require separate vision validation")
        ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
        if len(ids) != row["input_tokens"] or len(ids) + output_tokens > config.max_model_len:
            raise ValueError("case token count or total context budget mismatch")
        prompts.append({"prompt_token_ids": ids})
    if not prompts:
        raise ValueError("empty acceptance corpus")
    return prompts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--cases", required=True, help="local JSONL: messages and exact input_tokens; use nonprivate acceptance cases")
    p.add_argument("--output", required=True)
    p.add_argument("--output-tokens", type=int, default=16)
    a = p.parse_args()
    config = load(a.config)
    if not 1 <= a.output_tokens <= config.max_output_tokens:
        p.error("--output-tokens must be positive and within configured max_output_tokens")
    if not Path(a.cases).is_file():
        p.error("--cases must name an existing local JSONL file")
    native = native_loading(config.repository.path)
    if native:
        target = Path(a.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"status": "outside_validation_scope", "real_forward": False,
            "native_loading": native,
            "reason": "NVFP4 is compatibility-only; acceptance is INT4/MXFP4 weights with BF16/FP8 KV"}, indent=2))
        raise SystemExit(2)
    if selected(config) != 'vllm':
        target = Path(a.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({'status': 'blocked', 'real_forward': False,
                                     'reason': 'CUDA harness requires the vLLM backend; MLX has independent validation'}, indent=2))
        raise SystemExit(2)
    hardware = detect()
    plan = resolve(config, hardware)
    cuda = cuda_plan(config, hardware)
    patched = patch_policy(config, hardware)
    report = {"hardware": hardware, "execution": plan, "cuda_version_policy": cuda,
              "mtp_plan": speculation_plan(config), "status": "blocked", "real_forward": False}
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    report['upstream_patch_policy'] = patched
    if not hardware["gpus"] or not hardware["packages"].get("vllm") or not (hardware.get("cuda_runtime") or {}).get("available") or plan["problems"] or cuda['problems'] or patched['problems']:
        report["reason"] = "matching NVIDIA GPU, CUDA PyTorch, vLLM and compatible profile required"
        target.write_text(json.dumps(report, indent=2))
        raise SystemExit(2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.update(engine_environment(config, plan))
    try:
        inventory = inspect_model(config.repository.path, full_hash=True)
        if inventory["adapter_config"] is not None or inventory["unmerged_adapter_tensors"]:
            raise ValueError("unmerged adapter cannot be passed as the main checkpoint")
        from vllm import LLM, SamplingParams
        kwargs = engine_kwargs(config, plan)
        engine = LLM(**kwargs)
        tokenizer = engine.get_tokenizer()
        prompts = acceptance_prompts(a.cases, tokenizer, config, a.output_tokens)
        report.update(model_fingerprint=inventory["fingerprint"], loaded_methods_by_worker=engine.apply_model(audit_model))
        started = time.perf_counter()
        outputs = engine.generate(prompts, SamplingParams(temperature=0, max_tokens=a.output_tokens), use_tqdm=False)
        if len(outputs) != len(prompts) or any(not x.outputs or not x.outputs[0].token_ids for x in outputs):
            raise ValueError("missing forward output")
        report.update(status="smoke_completed", real_forward=True, elapsed_s=time.perf_counter() - started,
                      worker_memory=engine.collective_rpc(memory),
                      cases=[{"input_tokens": len(x.prompt_token_ids), "output_tokens": len(x.outputs[0].token_ids),
                              "output_token_sha256": hashlib.sha256(json.dumps(x.outputs[0].token_ids).encode()).hexdigest()} for x in outputs],
                      limits="loaded class audit and forward smoke only; does not prove every expert ran, CUDA kernel trace, numerical parity, vision inputs, safety quality, MTP speedup or all-context stability")
    except Exception as e:
        report.update(status="failed", error_type=type(e).__name__)
    target.write_text(json.dumps(report, indent=2))
    if not report["real_forward"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

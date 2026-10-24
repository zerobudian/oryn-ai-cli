"""Real local vLLM load/forward audit. A successful smoke run is not a quality or throughput verdict."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

from budian.config import load
from budian.hardware import detect
from budian.model import inspect_model
from budian.optimization import resolve
from budian.rtx_policy import runtime_environment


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--cases", required=True, help="local JSONL: messages and exact input_tokens; use nonprivate acceptance cases")
    p.add_argument("--output", required=True)
    p.add_argument("--output-tokens", type=int, default=16)
    a = p.parse_args()
    config = load(a.config)
    hardware = detect()
    plan = resolve(config, hardware)
    report = {"hardware": hardware, "execution": plan, "status": "blocked", "real_forward": False}
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not hardware["gpus"] or not hardware["packages"].get("vllm") or not (hardware.get("cuda_runtime") or {}).get("available") or plan["problems"]:
        report["reason"] = "matching NVIDIA GPU, CUDA PyTorch, vLLM and compatible profile required"
        target.write_text(json.dumps(report, indent=2))
        raise SystemExit(2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.update(VLLM_NO_USAGE_STATS="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_LOGGING_LEVEL="ERROR")
    os.environ.update(runtime_environment(config, plan))
    try:
        inventory = inspect_model(config.repository.path, full_hash=True)
        if inventory["adapter_config"] or inventory["unmerged_adapter_tensors"]:
            raise ValueError("unmerged adapter cannot be passed as the main checkpoint")
        from vllm import LLM, SamplingParams
        kwargs = {"model": config.repository.path, "dtype": config.activation_dtype,
                  "max_model_len": config.max_model_len, "max_num_seqs": config.max_num_seqs,
                  "tensor_parallel_size": config.tensor_parallel_size,
                  "gpu_memory_utilization": config.gpu_memory_utilization,
                  "kv_cache_dtype": "auto" if config.kv_cache_dtype == "bfloat16" else config.kv_cache_dtype,
                  "enable_prefix_caching": config.retention != "zdr"}
        rename = {"chunked_prefill": "enable_chunked_prefill"}
        kwargs.update({rename.get(k, k): v for k, v in plan["options"].items()})
        if config.mtp_enabled:
            kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": config.mtp_draft_tokens}
        engine = LLM(**kwargs)
        tokenizer = engine.get_tokenizer()
        prompts = []
        for line in Path(a.cases).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
            if len(ids) != row["input_tokens"] or len(ids) + a.output_tokens > config.max_model_len:
                raise ValueError("case token count or total context budget mismatch")
            prompts.append({"prompt_token_ids": ids})
        if not prompts:
            raise ValueError("empty acceptance corpus")
        report.update(model_fingerprint=inventory["fingerprint"], loaded_methods_by_worker=engine.apply_model(audit_model))
        started = time.perf_counter()
        outputs = engine.generate(prompts, SamplingParams(temperature=0, max_tokens=a.output_tokens), use_tqdm=False)
        if len(outputs) != len(prompts) or any(not x.outputs or not x.outputs[0].token_ids for x in outputs):
            raise ValueError("missing forward output")
        report.update(status="smoke_completed", real_forward=True, elapsed_s=time.perf_counter() - started,
                      worker_memory=engine.collective_rpc(memory),
                      cases=[{"input_tokens": len(x.prompt_token_ids), "output_tokens": len(x.outputs[0].token_ids),
                              "output_token_sha256": hashlib.sha256(json.dumps(x.outputs[0].token_ids).encode()).hexdigest()} for x in outputs],
                      limits="loaded class audit and forward smoke only; does not prove every expert ran, CUDA kernel trace, numerical parity, safety quality, MTP speedup or all-context stability")
    except Exception as e:
        report.update(status="failed", error_type=type(e).__name__)
    target.write_text(json.dumps(report, indent=2))
    if not report["real_forward"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

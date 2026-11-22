# Standard and Ultra: Maximum Scheduling Optimization

[中文](standard-ultra.md) | [English](standard-ultra.en.md)

`oryn serve /path/to/model --mode standard` or `--mode ultra` selects the serving mode. Ultra is the primary mode: a **maximum scheduling optimization plus first-party optimizations** that uses as much engine concurrency and GPU memory as the safety envelope allows, combined with Oryn's own admission, KV lifecycle, kernel-selection and MTP policies.

Ultra is not a single parameter preset, and it does not modify vLLM CUDA kernels. It changes gateway admission and resource policy; vLLM still owns continuous batching, CUDA Graphs and execution. The mode is independent of the Ada/Blackwell architecture policy and does not switch models, repack weights or hot-edit engine parameters.

## Optimization scope

| Layer | What Ultra does |
|---|---|
| Scheduling | Front-end admission up to the engine limit; scale-up after 2 consecutive low-pressure windows; bounded queue-driven growth (at most 1/8 of the limit); faster recovery when fresh headroom exists |
| Resources | GPU startup utilization target 0.92; host reserve 4GiB; pressure threshold 5% |
| KV lifecycle | Shares the session-KV observe spec, CPU KV budget and native LRU; does not change vLLM KV compute kernels |
| Kernels and MTP | Shares architecture-gated kernel selection; hybrid/GDN models use fixed-depth MTP to avoid the adaptive-verification failure |
| Access and retention | Gateway owns cache_salt, routing, priority and templates; ZDR/retention boundaries do not change with the mode |

First-party work is concentrated in gateway scheduling (adaptive admission, fair queueing, 429s, long-prefill limits), KV lifecycle (`SessionKVOffloadingSpec`, CPU KV budget), kernel-selection policy, MTP planning and acceptance tooling. Upstream vLLM CUDA kernels remain unmodified. Ultra gains must be measured on the target model and GPU; a configuration or label is not a performance claim.

## Target combination

Ultra targets **FP4 or INT4 weights plus FP8 KV**. FP8 weights remain compatibility-only and are not a new target.

- `kv_cache_dtype=fp8` is passed to vLLM as `--kv-cache-dtype fp8`; FP8 KV and FP8 weights are separate concerns.
- Only the first RTX 5090 run with NVFP4 + BF16 KV exists today. Loading, numerics, capacity and Ultra admission with FP4/INT4 + FP8 KV are unverified.
- Verification order: first prove FP8 KV loads and produces acceptable numerics, then compare Ultra/Standard TTFT and throughput. Do not claim an Ultra gain first.

## Mode parameters

| Automatic value | Standard | Ultra |
|---|---|---|
| GPU startup utilization target | 0.85 | 0.92 |
| Host memory reserve target | 8GiB | 4GiB |
| Front-end admission limit | 75% when the engine limit is >=16; small limits unchanged | Configured engine limit |
| Consecutive low-pressure windows for scale-up | 3 | 2 |
| Scale-up step with sustained headroom | 1 | Bounded by queue demand, at most 1/8 of the engine/admission limit |
| Headroom pressure threshold | 10% | 5% |

`gpu_memory_utilization=null` and `host_ram_reserve_gib=null` mean "follow the mode". Explicit values already stored in an old configuration remain effective and are not overwritten by a mode switch. The GPU budget also keeps a measured startup reserve with a 2GiB target floor; CPU KV mode has its own RAM/cgroup/shm ceilings. None of this prevents external processes from competing or every OOM. Ultra sets no software power limit and does not call nvidia-smi to change power limits.

`admission_max_concurrency` can explicitly override the mode's front-end admission limit, but must not exceed the engine `max_num_seqs`. For an engine limit of 32: Standard defaults to 24 and Ultra to 32. Set the field explicitly if Standard must also allow 32. Requests beyond the front-end budget receive an explainable 429; `--no-adaptive-admission` restores the static engine-limit path.

Runtime policy follows the real number of in-flight and queued requests: idle with none, latency with one, throughput with multiple. A request with multiple `n` outputs still counts as one request, while its sequence/token cost is reserved separately. The first request does not wait for batching. A single slow request's TTFT is not misread as multi-request congestion that shrinks later concurrency; under multiple requests the controller keeps fair queueing, long-prefill limits, hysteresis and pressure contraction, and Ultra recovers faster when fresh headroom and backlog exist. Status exposes actual requests, active sequences, workload objective, front-end limit, engine limit and resource policy.

These runtime changes act on gateway admission. vLLM continuous batching, CUDA Graph selection and native Adaptive Verification still own execution. Startup parameters without a safe interface are not hot-edited. A workload-objective label does not mean the run has measured the lowest single-request latency or the maximum multi-request throughput; paired tests on the target model/GPU are still required.

`oryn admission-plan` and `admission_recovery` in `GET /v1/oryn/status` show the low-pressure window count and per-step recovery slots actually in use. Both modes share the same architecture adaptation and baseline optimizations. Future kernel-scheduling candidates must measure single-request TTFT and saturated throughput separately, and prove a gain on the target hardware before adoption.

Ultra forbids the safety backend. OpenJEV has been removed; the optional decider is off by default in Standard. ZDR and retention boundaries follow each feature's acceptance state; selecting a mode does not make an unimplemented cache policy available.

## Ada INT4 entry

For automatic policy, Ada enters the specialized scheduling candidate only when the actual model configuration declares AWQ/GPTQ with bits=4. Other formats keep the upstream-compatible path. The INT4 label never forces Marlin, and FP4/INT4 encodings, scales, zero-points and packing are never mixed. The pinned vLLM auto_awq/auto_gptq path checks real layer and kernel conditions through the mixed-precision dispatcher; whether Marlin is chosen remains an upstream decision. These candidates have no GPU performance certification.

INT4 here means weight encoding, not that every GEMM uses integer Tensor Core instructions. W4A16 may compute with high-precision activations and unpacked weights. Actual operators, packing and gains must be verified on the target device. `examples/ultra-4090-int4.json` sets concurrency 32 and a 32K context starting point with an empty model path; fill in a real INT4/MTP checkpoint before starting. The example is not a capacity or throughput promise.

The MX converter does not support AWQ/GPTQ packed source formats, so it refuses to generate or execute MX recipes for them. Treating `.qweight` as an ordinary integer tensor would silently drop quantization metadata. Use native loading, or re-export the target quantization from a supported high-precision/FP8 base. The project does not substitute another model automatically.

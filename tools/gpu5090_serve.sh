#!/bin/bash
# Start the Oryn full stack for the 5090 acceptance run.
set -euo pipefail
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_CUDA_ARCH_LIST=12.0f
export VLLM_DISABLED_KERNELS=FlashInferCuteDslNvFp4LinearKernel,FlashInferCutlassNvFp4LinearKernel,FlashInferB12xNvFp4LinearKernel,FlashInferTrtllmNvFp4LinearKernel,FlashInferCudnnNvFp4LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,FlashInferB12xNvFp4W4A16LinearKernel
export PYTHONUNBUFFERED=1
export VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=fp4_gemm
export BUDIAN_API_KEY=$(cat /root/autodl-tmp/oryn/.budian/api-key 2>/dev/null || echo fixture-key)
cd /root/autodl-tmp/oryn
exec .venv/bin/oryn serve --model /root/autodl-tmp/models/qwen38-27b-nvfp4-fp8 \
  --config examples/gpu-5090.json --mode "${ORYN_MODE:-standard}" \
  --max-num-seqs "${ORYN_SEQS:-32}" --no-system-prompt "$@"

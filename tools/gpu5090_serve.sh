#!/bin/bash
# Start the Oryn full stack for the 5090 acceptance run.
set -euo pipefail
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
export BUDIAN_API_KEY=$(cat /root/autodl-tmp/oryn/.budian/api-key 2>/dev/null || echo fixture-key)
cd /root/autodl-tmp/oryn
exec .venv/bin/oryn serve --model /root/autodl-tmp/models/qwen38-27b-nvfp4-fp8 \
  --config examples/gpu-5090.json --mode "${ORYN_MODE:-standard}" \
  --max-num-seqs "${ORYN_SEQS:-32}" --no-system-prompt "$@"

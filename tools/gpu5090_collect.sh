#!/bin/bash
# Collect acceptance evidence from the running stack.
set -uo pipefail
cd /root/autodl-tmp/oryn
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export BUDIAN_API_KEY=$(cat .budian/api-key 2>/dev/null || echo fixture-key)
OUT=/root/autodl-tmp/gpu5090
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,driver_version,compute_cap --format=csv,noheader > "$OUT/nvidia-smi.txt"
nvidia-smi > "$OUT/nvidia-smi-full.txt"
curl -sf http://127.0.0.1:8000/metrics > "$OUT/backend-metrics.txt"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/oryn-status.json"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/models > "$OUT/models.json"
oryn --config examples/gpu-5090.json status > "$OUT/gateway-status.json" 2>&1
cp examples/gpu-5090.json "$OUT/resolved-config.json"
tail -200 /root/autodl-tmp/serve.log > "$OUT/serve-tail.log"
grep -E "SessionKVOffloadingSpec|session KV observe|spec_decode|MTP|error|Error" /root/autodl-tmp/serve.log | tail -60 > "$OUT/serve-key-lines.log"
cp -r "$OUT/functional" "$OUT/functional-final" 2>/dev/null || true
sha256sum /root/autodl-tmp/models/qwen38-27b-nvfp4-fp8/*.safetensors /root/autodl-tmp/models/qwen38-27b-nvfp4-fp8/config.json > "$OUT/model-sha256.txt"
echo COLLECTED

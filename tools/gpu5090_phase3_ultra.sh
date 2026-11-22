#!/bin/bash
# Restart in Ultra with MTP left at its planned setting, then run the 8K and long matrix.
set -uo pipefail
cd /root/autodl-tmp/oryn
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export BUDIAN_API_KEY=$(cat .budian/api-key 2>/dev/null || echo fixture-key)
OUT=/root/autodl-tmp/gpu5090
TOKENIZER=${ORYN_TOKENIZER:-/root/autodl-tmp/models/qwen38-27b-nvfp4-fp8}
LONG=${ORYN_LONG_TOKENS:-60416}
mkdir -p "$OUT"
log() { echo "### $(date +%H:%M:%S) $*"; }

log "stopping MTP-off stack"
oryn --config examples/gpu-5090.json stop >/dev/null 2>&1 || true
sleep 3
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill "$pid" 2>/dev/null; done
for pid in $(ps -eo pid,args | awk '/oryn serve/ && !/awk/ {print $1}'); do kill "$pid" 2>/dev/null; done
sleep 2

log "starting ultra"
ORYN_MODE=ultra nohup bash /root/autodl-tmp/gpu5090_serve.sh > /root/autodl-tmp/serve-ultra.log 2>&1 &
for _ in $(seq 1 240); do
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status >/dev/null && break
  sleep 5
done
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-ultra-ready.json"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/configuration > "$OUT/configuration-ultra.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$OUT/gpu-ultra-ready.txt"

run_load() {
  name=$1; input=$2; output=$3; concurrency=$4; timeout=${5:-600}
  log "load $name input=$input concurrency=$concurrency"
  python tools/gpu_load.py --input-tokens "$input" --output-tokens "$output" \
    --tokenizer "$TOKENIZER" --concurrency "$concurrency" --timeout "$timeout" \
    --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  log "load $name rc=$?"
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-$name.json"
}

run_load ultra-8k-c1 8192 512 1 300
run_load ultra-8k-c8 8192 512 8 600
run_load ultra-8k-c18 8192 512 18 600
run_load ultra-long-c1 "$LONG" 2048 1 900
run_load ultra-long-c18 "$LONG" 2048 18 90
log "ultra phase done"

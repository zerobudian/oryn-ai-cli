#!/bin/bash
# Restart with MTP disabled, then repeat the same 8K matrix for a paired comparison.
# Ultra is deliberately NOT combined here: it would confound MTP with scheduling.
set -uo pipefail
cd /root/autodl-tmp/oryn
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export BUDIAN_API_KEY=$(cat .budian/api-key 2>/dev/null || echo fixture-key)
OUT=/root/autodl-tmp/gpu5090
TOKENIZER=${ORYN_TOKENIZER:-/root/autodl-tmp/models/qwen38-27b-nvfp4-fp8}
mkdir -p "$OUT"
log() { echo "### $(date +%H:%M:%S) $*"; }

log "stopping MTP-on stack"
oryn --config examples/gpu-5090.json stop >/dev/null 2>&1 || true
sleep 3
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill "$pid" 2>/dev/null; done
for pid in $(ps -eo pid,args | awk '/oryn serve/ && !/awk/ {print $1}'); do kill "$pid" 2>/dev/null; done
sleep 2

log "starting standard with --no-enable-mtp"
ORYN_MODE=standard nohup bash /root/autodl-tmp/gpu5090_serve.sh --no-enable-mtp > /root/autodl-tmp/serve-mtpoff.log 2>&1 &
for _ in $(seq 1 240); do
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status >/dev/null && break
  sleep 5
done
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-mtpoff-ready.json"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/configuration > "$OUT/configuration-mtpoff.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$OUT/gpu-mtpoff-ready.txt"

run_load() {
  name=$1; input=$2; output=$3; concurrency=$4; timeout=${5:-600}
  log "load $name input=$input concurrency=$concurrency"
  python tools/gpu_load.py --input-tokens "$input" --output-tokens "$output" \
    --tokenizer "$TOKENIZER" --concurrency "$concurrency" --timeout "$timeout" \
    --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  log "load $name rc=$?"
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-$name.json"
}

run_load mtpoff-8k-c1 8192 512 1 300
run_load mtpoff-8k-c8 8192 512 8 600
run_load mtpoff-8k-c18 8192 512 18 600

for c in 1 8 18; do
  [ -f "$OUT/8k-c$c.json" ] && python tools/gpu_compare.py \
    --on "$OUT/8k-c$c.json" --off "$OUT/mtpoff-8k-c$c.json" \
    --output "$OUT/mtp-pair-c$c.json" >/dev/null 2>&1 || true
done
log "mtp-off phase done"

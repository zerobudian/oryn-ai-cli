#!/bin/bash
# Phase 2: Ultra mode with MTP disabled (single restart), max concurrency 18.
set -uo pipefail
cd /root/autodl-tmp/oryn
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export BUDIAN_API_KEY=$(cat .budian/api-key 2>/dev/null || echo fixture-key)
OUT=/root/autodl-tmp/gpu5090
log() { echo "### $(date +%H:%M:%S) $*"; }

log "stopping standard stack"
oryn --config examples/gpu-5090.json stop > "$OUT/stop-standard.json" 2>&1 || true
sleep 3
for p in $(ps -eo pid,args | grep "[o]ryn serve" | awk '{print $1}'); do kill "$p" 2>/dev/null; done
sleep 2
nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$OUT/gpu-before-ultra.txt"

log "starting ultra + mtp off"
nohup bash /root/autodl-tmp/gpu5090_serve.sh --no-enable-mtp > /root/autodl-tmp/serve-ultra.log 2>&1 &
for i in $(seq 1 240); do
  if curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status >/dev/null; then break; fi
  sleep 5
done
log "ultra gateway up"
cp /root/autodl-tmp/serve-ultra.log /root/autodl-tmp/serve-ultra-head.log
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-ultra-ready.json"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/configuration > "$OUT/configuration-ultra.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$OUT/gpu-ultra-ready.txt"

run_load() {
  name=$1; shift
  log "load $name"
  python tools/gpu_load.py --input-tokens "$1" --output-tokens "$2" --concurrency "$3" --timeout "${4:-600}" \
    --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  log "load $name rc=$? $(python -c "import json;d=json.load(open('$OUT/$name.json'));print('ok',d['ok'],'of',d['requests'],'ttft',d['ttft_p50_seconds'],'out_tps',d['output_tokens_per_second'])" 2>/dev/null)"
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-$name.json"
}

if [ "${ORYN_FAST:-0}" = 1 ]; then
  run_load ultra-8k-c1 8192 512 1 300
  run_load ultra-8k-c18 8192 512 18 600
else
  run_load ultra-8k-c1 8192 512 1 300
  run_load ultra-8k-c18 8192 512 18 600
  run_load ultra-64k-c1 65536 2048 1 900
fi
log "phase2 done"

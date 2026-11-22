#!/bin/bash
# Phase 1: stack smoke, VLM, then the throughput matrix (max c18).
set -uo pipefail
cd /root/autodl-tmp/oryn
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export BUDIAN_API_KEY=$(cat .budian/api-key 2>/dev/null || echo fixture-key)
export ORYN_API=http://127.0.0.1:6006
export ORYN_BACKEND=http://127.0.0.1:8000
OUT=/root/autodl-tmp/gpu5090
mkdir -p "$OUT"
log() { echo "### $(date +%H:%M:%S) $*"; }

# Wait for gateway readiness (max 20 min, model load included).
for i in $(seq 1 240); do
  if curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status >/dev/null; then break; fi
  sleep 5
done
log "gateway up"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-after-ready.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$OUT/gpu-after-ready.txt"

log "vlm+session smoke"
python /root/autodl-tmp/gpu_session_test.py > "$OUT/session-vlm.json" 2> "$OUT/session-vlm.err"
log "smoke rc=$? $(tail -c 300 "$OUT/session-vlm.err" | tr '\n' ' ')"

run_load() {
  name=$1; shift
  log "load $name"
  python tools/gpu_load.py --input-tokens "$1" --output-tokens "$2" --concurrency "$3" --timeout "${4:-600}" \
    --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  log "load $name rc=$? $(python -c "import json;d=json.load(open('$OUT/$name.json'));print('ok',d['ok'],'of',d['requests'],'ttft',d['ttft_p50_seconds'],'out_tps',d['output_tokens_per_second'])" 2>/dev/null)"
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-$name.json"
}

run_load 8k-c1 8192 512 1 300
run_load 64k-c1 65536 2048 1 900
run_load 8k-c18 8192 512 18 600
run_load 64k-c18 65536 2048 18 150
run_load 64k-c8 65536 2048 8 150
run_load 64k-c2 65536 2048 2 900
run_load 8k-c8 8192 512 8 600
log "phase1 done"

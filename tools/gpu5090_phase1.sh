#!/bin/bash
# Standard mode, MTP as planned (fixed depth 1 on hybrid models).
# VLM runs first, before any long-context request can fill the prefix cache.
set -uo pipefail
cd /root/autodl-tmp/oryn
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export BUDIAN_API_KEY=$(cat .budian/api-key 2>/dev/null || echo fixture-key)
export ORYN_API=http://127.0.0.1:6006
export ORYN_BACKEND=http://127.0.0.1:8000
OUT=/root/autodl-tmp/gpu5090
TOKENIZER=${ORYN_TOKENIZER:-/root/autodl-tmp/models/qwen38-27b-nvfp4-fp8}
LONG=${ORYN_LONG_TOKENS:-60416}
SERVE_LOG=/root/autodl-tmp/serve.log
mkdir -p "$OUT"
log() { echo "### $(date +%H:%M:%S) $*"; }

wait_ready() {
  for _ in $(seq 1 240); do
    curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status >/dev/null && return 0
    sleep 5
  done
  return 1
}

wait_ready || { log "gateway did not become ready"; exit 1; }
log "gateway up"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-standard-ready.json"
curl -sf http://127.0.0.1:8000/metrics > "$OUT/metrics-before.txt"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$OUT/gpu-standard-ready.txt"

log "vlm+session smoke first"
python /root/autodl-tmp/gpu_session_test.py > "$OUT/session-vlm.json" 2> "$OUT/session-vlm.err"
log "vlm rc=$?"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-after-vlm.json"

# A long-context run leaves prefix-cache blocks pinned; admission then reports
# resource_pressure even while idle. Restart after the VLM smoke so the
# throughput matrix starts from a clean KV pool.
if [ "${ORYN_RESTART_AFTER_VLM:-1}" = 1 ]; then
  log "restarting after VLM for a clean throughput baseline"
  oryn --config examples/gpu-5090.json stop >/dev/null 2>&1 || true
  sleep 3
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill "$pid" 2>/dev/null; done
  for pid in $(ps -eo pid,args | awk '/oryn serve/ && !/awk/ {print $1}'); do kill "$pid" 2>/dev/null; done
  sleep 2
  nohup bash /root/autodl-tmp/gpu5090_serve.sh > /root/autodl-tmp/serve-throughput.log 2>&1 &
  SERVE_LOG=/root/autodl-tmp/serve-throughput.log
  wait_ready || { log "restart failed"; exit 1; }
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-throughput-ready.json"
  curl -sf http://127.0.0.1:8000/metrics > "$OUT/metrics-before-throughput.txt"
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$OUT/gpu-throughput-ready.txt"
fi

run_load() {
  name=$1; input=$2; output=$3; concurrency=$4; timeout=${5:-600}
  log "load $name input=$input concurrency=$concurrency"
  python tools/gpu_load.py --input-tokens "$input" --output-tokens "$output" \
    --tokenizer "$TOKENIZER" --concurrency "$concurrency" --timeout "$timeout" \
    --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  log "load $name rc=$?"
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-$name.json"
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader >> "$OUT/gpu-samples.csv"
}

curl -sf http://127.0.0.1:8000/metrics > "$OUT/metrics-matrix-before.txt"
run_load 8k-c1 8192 512 1 300
run_load 8k-c8 8192 512 8 600
run_load 8k-c18 8192 512 18 600
run_load long-c1 "$LONG" 2048 1 900
run_load long-c18 "$LONG" 2048 18 90

curl -sf http://127.0.0.1:8000/metrics > "$OUT/metrics-after.txt"
python tools/gpu_session_kv_check.py --before "$OUT/metrics-matrix-before.txt" \
  --after "$OUT/metrics-after.txt" --serve-log "$SERVE_LOG" \
  --output "$OUT/session-kv-check.json" >/dev/null 2>&1 || true
log "session-kv check rc=$?"
log "standard phase done"

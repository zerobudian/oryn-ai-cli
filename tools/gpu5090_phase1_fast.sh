#!/bin/bash
# Minimal acceptance: 8K/64K at c1 and c18 (capacity ceiling), then stop.
set -uo pipefail
cd /root/autodl-tmp/oryn
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export BUDIAN_API_KEY=fixture-key
export ORYN_API=http://127.0.0.1:6006
export ORYN_BACKEND=http://127.0.0.1:8000
OUT=/root/autodl-tmp/gpu5090
mkdir -p "$OUT"
log() { echo "### $(date +%H:%M:%S) $*"; }
for i in $(seq 1 120); do
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status >/dev/null && break
  sleep 3
done
log "gateway up"
curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-after-ready.json"
nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$OUT/gpu-after-ready.txt"
run_load() {
  name=$1; shift
  log "load $name"
  python tools/gpu_load.py --input-tokens "$1" --output-tokens "$2" --concurrency "$3" --timeout "${4:-600}" \
    --output "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  log "load $name rc=$?"
  curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status > "$OUT/status-$name.json"
}
run_load 8k-c1 8192 512 1 240
run_load 60k-c1 60416 2048 1 600
run_load 8k-c18 8192 512 18 420
run_load 60k-c18 60416 2048 18 90
log "fast phase done"
python /root/autodl-tmp/gpu_session_test.py > "$OUT/session-vlm.json" 2> "$OUT/session-vlm.err"
log "vlm rc=$?"

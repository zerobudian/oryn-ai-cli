#!/bin/bash
# Read-only CLI matrix for the 5090 acceptance run.
set -uo pipefail
cd /root/autodl-tmp/oryn
export PATH=/root/autodl-tmp/oryn/.venv/bin:$PATH
export BUDIAN_API_KEY=$(cat .budian/api-key 2>/dev/null || echo fixture-key)
OUT=/root/autodl-tmp/gpu5090/functional
mkdir -p "$OUT"
: > "$OUT/summary.jsonl"
run() {
  name=$1; shift
  start=$(date +%s%N)
  timeout 90 "$@" >"$OUT/$name.out" 2>&1
  rc=$?
  end=$(date +%s%N)
  printf '{"command": "%s", "exit": %s, "seconds": %.1f, "bytes": %s}\n' \
    "$name" "$rc" "$(( (end - start) / 1000000000 ))" "$(stat -c%s "$OUT/$name.out")" >> "$OUT/summary.jsonl"
  echo "== $name rc=$rc"
}
CFG="--config examples/gpu-5090.json"
run help oryn --help
run gpu oryn gpu
run cuda-plan oryn $CFG cuda-plan
run host-kv-plan oryn $CFG host-kv-plan
run mtp-plan oryn $CFG mtp-plan
run optimization-plan oryn $CFG optimization-plan
run admission-plan oryn $CFG admission-plan
run service-plan oryn $CFG service-plan
run backend-plan oryn $CFG backend-plan
run preflight oryn $CFG preflight
run recommend oryn $CFG recommend
run tuning-grid oryn $CFG tuning-grid
run config-show oryn $CFG config show
run inspect oryn $CFG inspect
run conversion-template oryn $CFG conversion-template --output "$OUT/conversion.json"
run systemd-unit oryn $CFG systemd-unit --output "$OUT/oryn.service"
run service-install oryn $CFG service-install
run release-status oryn $CFG release-status --deployment-root /root/autodl-tmp/no-release
run status oryn $CFG status
run models curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/models
run oryn-status curl -sf -H "Authorization: Bearer $BUDIAN_API_KEY" http://127.0.0.1:6006/v1/oryn/status
run metrics curl -sf http://127.0.0.1:8000/metrics
echo done

#!/bin/bash
# Fetch the GPU acceptance evidence before the instance is shut down.
# Usage:
#   ORYN_GPU_HOST=connect.example.com ORYN_GPU_PORT=30105 \
#     tools/gpu5090_fetch.sh [DEST] [--shutdown]
# The SSH key is expected in the agent; no password is stored here.
set -euo pipefail
HOST=${ORYN_GPU_HOST:?set ORYN_GPU_HOST}
PORT=${ORYN_GPU_PORT:-30105}
USER=${ORYN_GPU_USER:-root}
DEST=
SHUTDOWN=0
for arg in "$@"; do
  case "$arg" in
    --shutdown) SHUTDOWN=1 ;;
    *) DEST=$arg ;;
  esac
done
DEST=${DEST:-docs/audit-gpu-5090-$(date +%Y%m%d-%H%M%S)}

mkdir -p "$DEST"
ARCHIVE="$DEST/gpu5090-$(date +%Y%m%d-%H%M%S).tar.gz"
echo "fetching $USER@$HOST:$PORT -> $ARCHIVE"
ssh -o BatchMode=yes -o ConnectTimeout=15 -p "$PORT" "$USER@$HOST" \
  'tar czf - -C /root/autodl-tmp gpu5090' > "$ARCHIVE"
files=$(tar tzf "$ARCHIVE" | wc -l | tr -d ' ')
if [ "$files" -lt 1 ]; then
  echo "empty archive; refusing to continue" >&2
  exit 1
fi
tar xzf "$ARCHIVE" -C "$DEST"
echo "evidence files: $files"
echo "extracted to: $DEST/gpu5090"
if [ "$SHUTDOWN" = 1 ]; then
  echo "shutting down the instance"
  ssh -o BatchMode=yes -o ConnectTimeout=15 -p "$PORT" "$USER@$HOST" \
    'sync; shutdown -h now' || true
fi

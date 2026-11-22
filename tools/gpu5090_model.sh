#!/bin/bash
# Download Qwen3.8-27B-INT4 from ModelScope with academic acceleration.
set -euo pipefail
source /etc/network_turbo >/dev/null 2>&1 || true
DIR=/root/autodl-tmp/models/qwen38-27b-awq-int4
mkdir -p "$DIR"
cd "$DIR"
BASE='https://www.modelscope.cn/api/v1/models/cyankiwi/Qwen3.8-27B-AWQ-INT4/repo?Revision=master&FilePath='
for file in model-00001-of-00005.safetensors model-00002-of-00005.safetensors \
            model-00003-of-00005.safetensors model-00004-of-00005.safetensors \
            model-00005-of-00005.safetensors; do
  curl -sL --retry 30 --retry-delay 5 -C - -o "$file" "${BASE}${file}" &
done
wait
for file in config.json configuration.json generation_config.json model.safetensors.index.json \
            tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja \
            preprocessor_config.json video_preprocessor_config.json; do
  curl -sL --retry 10 --retry-delay 3 -C - -o "$file" "${BASE}${file}"
done
rm -f ./*.incomplete
for file in model-0000*-of-00005.safetensors; do
  local_size=$(stat -c%s "$file")
  remote_size=$(curl -sIL "${BASE}${file}" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
  echo "$file local=$local_size remote=$remote_size $([ "$local_size" = "$remote_size" ] && echo MATCH || echo MISMATCH)"
done
du -sh "$DIR"
echo MODEL_DONE

#!/bin/bash
# Download Qwen3.8-27B mixed NVFP4+FP8 from ModelScope with academic acceleration.
set -euo pipefail
source /etc/network_turbo >/dev/null 2>&1 || true
DIR=/root/autodl-tmp/models/qwen38-27b-nvfp4-fp8
mkdir -p "$DIR"
cd "$DIR"
BASE='https://www.modelscope.cn/api/v1/models/primitive-ai/Qwen3.8-27B-mixed-NVFP4-FP8/repo?Revision=master&FilePath='
for file in model-00001.safetensors model-00002.safetensors model-00003.safetensors \
            model-00004.safetensors model-00005.safetensors; do
  curl -sL --retry 30 --retry-delay 5 -C - -o "$file" "${BASE}${file}" &
done
wait
for file in config.json configuration.json generation_config.json model.safetensors.index.json \
            tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja \
            preprocessor_config.json video_preprocessor_config.json; do
  curl -sL --retry 10 --retry-delay 3 -C - -o "$file" "${BASE}${file}"
done
rm -f ./*.incomplete
declare -A EXPECT=(
  [model-00001.safetensors]=5576568136
  [model-00002.safetensors]=4323403080
  [model-00003.safetensors]=4313473896
  [model-00004.safetensors]=4299398672
  [model-00005.safetensors]=3697708664
)
for file in "${!EXPECT[@]}"; do
  local_size=$(stat -c%s "$file")
  echo "$file local=$local_size expected=${EXPECT[$file]} $([ "$local_size" = "${EXPECT[$file]}" ] && echo MATCH || echo MISMATCH)"
done
du -sh "$DIR"
echo MODEL_DONE

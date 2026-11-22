#!/bin/bash
# Download Qwen3.8-27B mixed NVFP4+FP8 from ModelScope with academic acceleration.
# Each shard is written to a .part file, size+SHA256 checked against the published
# manifest, and only then renamed. A single writer per file avoids the
# concurrent-resume corruption that silently produced oversized shards.
set -euo pipefail
unset http_proxy https_proxy
DIR=/root/autodl-tmp/models/qwen38-27b-nvfp4-fp8
BASE='https://www.modelscope.cn/api/v1/models/primitive-ai/Qwen3.8-27B-mixed-NVFP4-FP8/repo?Revision=master&FilePath='
mkdir -p "$DIR"
cd "$DIR"

fetch() {  # fetch FILE EXPECTED_BYTES SHA256
  local file=$1 expected=$2 digest=$3 attempt size actual
  for attempt in 1 2 3 4 5; do
    if [ -f "$file" ] && [ "$(sha256sum "$file" | cut -d' ' -f1)" = "$digest" ]; then
      echo "$file already verified"
      return 0
    fi
    rm -f "$file.part"
    # A resume is only safe on the .part file; the destination is never open.
    curl -sL --retry 10 --retry-delay 5 -C - -o "$file.part" "${BASE}${file}" || true
    size=$(stat -c%s "$file.part" 2>/dev/null || echo 0)
    if [ "$size" != "$expected" ]; then
      echo "$file attempt $attempt size=$size expected=$expected"
      continue
    fi
    actual=$(sha256sum "$file.part" | cut -d' ' -f1)
    if [ "$actual" != "$digest" ]; then
      echo "$file attempt $attempt sha256=$actual expected=$digest"
      rm -f "$file.part"
      continue
    fi
    mv -f "$file.part" "$file"
    echo "$file OK"
    return 0
  done
  echo "$file FAILED after $attempt attempts"
  return 1
}

declare -A SIZE=(
  [model-00001.safetensors]=5576568136
  [model-00002.safetensors]=4323403080
  [model-00003.safetensors]=4313473896
  [model-00004.safetensors]=4299398672
  [model-00005.safetensors]=3697708664
)
declare -A SHA=(
  [model-00001.safetensors]=5ea649ce0c9ca6dd4b1d304695f00a1e630f5f477b6ac5188377bdea0126471a
  [model-00002.safetensors]=0c28dd26f9d92446789b9647392707f0da55789da1bf1aba426f5fb7c51e1264
  [model-00003.safetensors]=0c5e70b6021210f50539524eecc987b3b9a113ee72f0ba1804801a176d5e6061
  [model-00004.safetensors]=c930a3f846103baec08a04e644942084d3fc3ba431a8dfda0605c0b139092e52
  [model-00005.safetensors]=408d584e870943e71c254d13ff52e03f1ef721274e7917d8ebd457c47903da49
)

for file in "${!SIZE[@]}"; do
  fetch "$file" "${SIZE[$file]}" "${SHA[$file]}" &
done
wait

for file in config.json configuration.json generation_config.json model.safetensors.index.json \
            tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja \
            preprocessor_config.json video_preprocessor_config.json; do
  curl -sL --retry 30 --retry-delay 5 -C - -o "$file" "${BASE}${file}"
done
rm -f ./*.part ./*.incomplete

du -sh "$DIR"
echo MODEL_DONE

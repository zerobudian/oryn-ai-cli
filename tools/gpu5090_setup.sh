#!/bin/bash
# Fresh RTX 5090 instance setup. Expects /root/autodl-tmp/oryn-slim.tar.gz.
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
ROOT=/root/autodl-tmp
cd "$ROOT"
rm -rf oryn
mkdir -p oryn
tar xzf "$ROOT/oryn-slim.tar.gz" -C oryn
cd oryn
python -m venv .venv
export PATH="$PWD/.venv/bin:$PATH"
.venv/bin/pip install -q -U pip
.venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple uv
.venv/bin/python -m uv pip install --python .venv/bin/python \
  -i https://pypi.tuna.tsinghua.edu.cn/simple 'vllm==0.32.0'
.venv/bin/python -m uv pip install --python .venv/bin/python \
  -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
.venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple ninja
.venv/bin/python -c 'import vllm, torch, budian; print("SETUP_OK", vllm.__version__, torch.__version__, torch.cuda.is_available())'

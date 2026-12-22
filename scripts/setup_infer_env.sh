#!/usr/bin/env bash
# Build the inference environments and the CUDA 13.0 forward-compat libs.
#   .venv-infer    vLLM 0.35 + transformers 5.24 (Nemotron needs >=5.23) + laya, anyjev, clients
#   .venv-vllm034  vLLM 0.34 only, for T-Decision-1 (its attention override is rejected by vLLM 0.35)
# Both use uv-managed CPython 3.12: Triton JIT-compiles a C helper and needs Python.h, which the system
# python3.12 here lacks.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
COMPAT_DEB=cuda-compat-13-0_580.196.11-1ubuntu1_amd64.deb
COMPAT_SHA=c0b46764a398c80fee02b6d7befec4f943e76b8b94f58cdac7b02bf4709efab7
uv python install 3.12
PY=$(uv python find 3.12 --python-preference only-managed)
rm -rf .venv-infer .venv-vllm034
uv venv .venv-infer --python "$PY"
uv pip install --python .venv-infer/bin/python "vllm==0.35.0" "transformers>=5.23,<5.25" "huggingface_hub>=0.30" hf_xet \
  httpx aiohttp openai pytest scikit-learn "laya==0.6.0" "vegaml==0.20.8" "anyjev==0.3.0"
uv pip install --python .venv-infer/bin/python -e .
uv venv .venv-vllm034 --python "$PY"
uv pip install --python .venv-vllm034/bin/python "vllm==0.34.0"
mkdir -p .tools/cuda-compat-13-0 && cd .tools/cuda-compat-13-0
[[ -f $COMPAT_DEB ]] || curl -sSfO "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/$COMPAT_DEB"
echo "$COMPAT_SHA  $COMPAT_DEB" | sha256sum -c -
rm -rf root && dpkg-deb -x "$COMPAT_DEB" root
cd "$ROOT"
for v in .venv-infer .venv-vllm034; do
  ( DCC_VENV=$v; . scripts/infer_env.sh && python -I -c "import torch, vllm; assert torch.cuda.is_available(); print('$v', 'vllm', vllm.__version__, 'cuda ok')" )
done

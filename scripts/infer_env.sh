# Source this before running anything in the inference venvs:  [DCC_VENV=.venv-vllm034] . scripts/infer_env.sh
# The host driver (570, CUDA 12.8) is older than the CUDA 13.0 runtime that torch 2.14 / vLLM 0.34-0.35 ship
# with. NVIDIA's CUDA forward-compatibility libraries (official, data-center GPUs such as the A100) bridge the
# gap without touching the system driver; they live in .tools/ and only affect processes that source this file.
_DCC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_DCC_COMPAT="$_DCC_ROOT/.tools/cuda-compat-13-0/root/usr/local/cuda-13.0/compat"
export LD_LIBRARY_PATH="$_DCC_COMPAT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_LIBCUDA_PATH="$_DCC_COMPAT"          # Triton's JIT helper must link the same libcuda
# FlashInfer JIT-compiles its sampling kernels with the system nvcc (CUDA 12.3 here), which is too old for
# the flags it passes; vLLM falls back to PyTorch sampling (we only read greedy logprobs anyway).
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PATH="$_DCC_ROOT/${DCC_VENV:-.venv-infer}/bin:$PATH"   # choose with DCC_VENV=.venv-vllm034

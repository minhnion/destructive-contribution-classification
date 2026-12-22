#!/usr/bin/env bash
# Smoke-test the vLLM-served checkpoints one at a time: start the server with the recipe from the model card
# (adapted to one shared A100 80GB), send the two toy edits through scripts/smoke_models.py, stop the server.
# Usage: scripts/smoke_vllm.sh [name ...]   (default: all)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
. scripts/infer_env.sh
PYI="$ROOT/.venv-infer/bin/python"   # clients always run in .venv-infer
PORT=8100; SHIM_PORT=8101; URL="http://127.0.0.1:$PORT"
log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

args_for() {
  local common=(--host 127.0.0.1 --port "$PORT" --served-model-name "$1" --gpu-memory-utilization 0.80)
  case "$1" in
    gpt-oss-safeguard-20b)  echo "${common[@]} --max-model-len 16384" ;;
    # hybrid (gated delta-net) model: one state block per running sequence, so cap concurrent sequences
    qwen3.8-27b)            echo "${common[@]} --max-model-len 16384 --max-num-seqs 64 --max-logprobs 20 --limit-mm-per-prompt {\"image\":0,\"video\":0}" ;;
    # card recipe assumes a whole 80 GB GPU (32k context, 49k batched tokens); 27B needs a 16k text-only budget here
    t-decision-1-27b)
      echo "${common[@]/0.80/0.83} --dtype bfloat16 --max-model-len 16384 --max-num-batched-tokens 16384 --max-num-seqs 64 --limit-mm-per-prompt {\"image\":0} --no-enable-prefix-caching --no-enable-chunked-prefill --enforce-eager --logprobs-mode raw_logprobs" ;;
    t-decision-1-9b)
      echo "${common[@]} --dtype bfloat16 --max-model-len 32768 --max-num-batched-tokens 49152 --no-enable-prefix-caching --no-enable-chunked-prefill --enforce-eager --logprobs-mode raw_logprobs" ;;
    openjev-fp8)
      echo "--host 127.0.0.1 --port $PORT --served-model-name qwen --gpu-memory-utilization 0.80 --enable-prefix-caching --max-model-len 16384 --limit-mm-per-prompt {\"image\":1} --max-num-seqs 16 --max-logprobs 64 --gdn-prefill-backend triton --quantization fp8" ;;
  esac
}

stop_pid() { [[ -n "${1:-}" ]] && kill "$1" 2>/dev/null && { for _ in $(seq 60); do kill -0 "$1" 2>/dev/null || return 0; sleep 1; done; kill -9 "$1" 2>/dev/null; }; return 0; }

smoke_one() {
  local name=$1
  local srvlog="logs/smoke_vllm.$name.log" shim_pid="" t0 status=0
  log "SERVE $name"; t0=$(date +%s)
  # shellcheck disable=SC2046  # args_for output is meant to be word-split
  local vllm_bin="$ROOT/.venv-infer/bin/vllm"
  [[ $name == t-decision-* ]] && vllm_bin="$ROOT/.venv-vllm034/bin/vllm"   # vLLM 0.35 rejects its attention override
  "$vllm_bin" serve "models/$name" $(args_for "$name") > "$srvlog" 2>&1 &
  local pid=$!
  for _ in $(seq 1200); do
    curl -sf "$URL/health" >/dev/null 2>&1 && break
    kill -0 "$pid" 2>/dev/null || { log "FAIL  $name: server exited during startup (tail of $srvlog):"; grep -E "Error|error|CUDA|memory" "$srvlog" | tail -5; return 1; }
    sleep 1
  done
  curl -sf "$URL/health" >/dev/null 2>&1 || { log "FAIL  $name: not healthy after 20 min"; stop_pid "$pid"; return 1; }
  log "READY $name after $(( $(date +%s) - t0 ))s; GPU used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  if [[ $name == openjev-fp8 ]]; then
    VLLM="$URL/v1" TOKENIZER="models/openjev-fp8" READOUT_T=0.85 READOUT_NOUL_T=1.829074 READOUT_NOUL_BIAS=0 \
    READOUT_TARGETED=1 READOUT_INSTR_STYLE=pyrepr SHIM_STAGGER=1 \
      "$PYI" -I models/openjev-helper/helper/shim.py --host 127.0.0.1 --port "$SHIM_PORT" > "logs/smoke_vllm.openjev-shim.log" 2>&1 &
    shim_pid=$!
    for _ in $(seq 120); do (echo > /dev/tcp/127.0.0.1/$SHIM_PORT) 2>/dev/null && break; kill -0 "$shim_pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$shim_pid" 2>/dev/null || log "FAIL  openjev shim exited: $(tail -1 logs/smoke_vllm.openjev-shim.log)"
  fi
  "$PYI" -I scripts/smoke_models.py vllm "$name" --url "$URL" --shim-url "http://127.0.0.1:$SHIM_PORT" || status=1
  [[ $name == qwen3.8-27b ]] && { "$PYI" -I scripts/smoke_models.py vllm anyjev-qwen3.8-27b --url "$URL" || status=1; }
  stop_pid "$shim_pid"; stop_pid "$pid"
  log "STOP  $name status=$status"
  return $status
}

names=("$@"); [[ ${#names[@]} -eq 0 ]] && names=(gpt-oss-safeguard-20b t-decision-1-9b openjev-fp8 t-decision-1-27b qwen3.8-27b)
overall=0
for n in "${names[@]}"; do smoke_one "$n" || overall=1; done
log "all done status=$overall"
exit $overall

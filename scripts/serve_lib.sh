# Shared by smoke_vllm.sh and bench_all.sh: how each checkpoint is served on this one shared A100 80GB.
# Source after scripts/infer_env.sh. Functions: args_for, start_server, stop_pid, start_shim, ollama_unload.
PORT=${PORT:-8100}; SHIM_PORT=${SHIM_PORT:-8101}; URL="http://127.0.0.1:$PORT"
log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

# args_for NAME [UTIL]: vLLM arguments (recipe from the model card, adapted to ~67 GiB free)
args_for() {
  local util=${2:-0.80}
  local common=(--host 127.0.0.1 --port "$PORT" --served-model-name "$1" --gpu-memory-utilization "$util")
  case "$1" in
    gpt-oss-safeguard-20b)  echo "${common[@]} --max-model-len 16384" ;;
    # hybrid (gated delta-net) model: one state block per running sequence, so cap concurrent sequences
    qwen3.8-27b)            echo "${common[@]} --max-model-len 16384 --max-num-seqs 96 --max-logprobs 20 --limit-mm-per-prompt {\"image\":0,\"video\":0}" ;;
    # card recipe assumes a whole 80 GB GPU (32k context, 49k batched tokens); 27B needs a 16k text-only budget here
    t-decision-1-27b)
      echo "${common[@]} --dtype bfloat16 --max-model-len 16384 --max-num-batched-tokens 16384 --max-num-seqs 64 --limit-mm-per-prompt {\"image\":0} --no-enable-prefix-caching --no-enable-chunked-prefill --enforce-eager --logprobs-mode raw_logprobs" ;;
    t-decision-1-9b)
      echo "${common[@]} --dtype bfloat16 --max-model-len ${MAX_LEN:-32768} --max-num-batched-tokens ${BATCH_TOKENS:-49152} --max-num-seqs ${MAX_SEQS:-256} --no-enable-prefix-caching --no-enable-chunked-prefill --enforce-eager --logprobs-mode raw_logprobs" ;;
    openjev-fp8)
      echo "--host 127.0.0.1 --port $PORT --served-model-name qwen --gpu-memory-utilization $util --enable-prefix-caching --max-model-len 16384 --limit-mm-per-prompt {\"image\":1} --max-num-seqs 16 --max-logprobs 64 --gdn-prefill-backend triton --quantization fp8" ;;
    *) echo "unknown model $1" >&2; return 1 ;;
  esac
}

default_util() {
  case "$1" in t-decision-1-27b) echo 0.83 ;; *) echo 0.80 ;; esac
}

stop_pid() { [[ -n "${1:-}" ]] && kill "$1" 2>/dev/null && { for _ in $(seq 90); do kill -0 "$1" 2>/dev/null || return 0; sleep 1; done; kill -9 "$1" 2>/dev/null; }; return 0; }

# The user's Ollama may (re)load a large model at any time; unload whatever it holds before a server starts.
ollama_unload() {
  local models
  models=$(curl -s --max-time 5 http://127.0.0.1:11434/api/ps 2>/dev/null | python3 -c 'import json,sys
try: print(" ".join(m["name"] for m in json.load(sys.stdin).get("models", [])))
except Exception: pass' 2>/dev/null)
  for m in $models; do
    log "unloading Ollama model $m to free GPU memory"
    curl -s --max-time 30 http://127.0.0.1:11434/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null
  done
}

# start_server NAME LOGFILE [UTIL]: sets SERVER_PID; returns 0 once /health answers, 1 if the server dies or hangs
start_server() {
  local name=$1 srvlog=$2 util=${3:-$(default_util "$1")} t0
  local vllm_bin="$ROOT/.venv-infer/bin/vllm"
  [[ $name == t-decision-* ]] && vllm_bin="$ROOT/.venv-vllm034/bin/vllm"   # vLLM 0.35 rejects its attention override
  ollama_unload
  t0=$(date +%s)
  # shellcheck disable=SC2046  # args_for output is meant to be word-split
  "$vllm_bin" serve "$ROOT/models/$name" $(args_for "$name" "$util") > "$srvlog" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1200); do
    curl -sf "$URL/health" >/dev/null 2>&1 && break
    kill -0 "$SERVER_PID" 2>/dev/null || { log "FAIL  $name: server exited during startup:"; grep -E "Error|error|CUDA|memory" "$srvlog" | tail -5; SERVER_PID=""; return 1; }
    sleep 1
  done
  curl -sf "$URL/health" >/dev/null 2>&1 || { log "FAIL  $name: not healthy after 20 min"; stop_pid "$SERVER_PID"; SERVER_PID=""; return 1; }
  log "READY $name (util $util) after $(( $(date +%s) - t0 ))s; GPU used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
}

# start_shim LOGFILE: OpenJev helper shim in front of the vLLM server (settings from the model card); sets SHIM_PID
start_shim() {
  VLLM="$URL/v1" TOKENIZER="$ROOT/models/openjev-fp8" READOUT_T=0.85 READOUT_NOUL_T=1.829074 READOUT_NOUL_BIAS=0 \
  READOUT_TARGETED=1 READOUT_INSTR_STYLE=pyrepr SHIM_STAGGER=1 \
    "$ROOT/.venv-infer/bin/python" -I "$ROOT/models/openjev-helper/helper/shim.py" --host 127.0.0.1 --port "$SHIM_PORT" > "$1" 2>&1 &
  SHIM_PID=$!
  for _ in $(seq 120); do (echo > /dev/tcp/127.0.0.1/$SHIM_PORT) 2>/dev/null && return 0; kill -0 "$SHIM_PID" 2>/dev/null || break; sleep 1; done
  log "FAIL  openjev shim did not start: $(tail -1 "$1")"; return 1
}

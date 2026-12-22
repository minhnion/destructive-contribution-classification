#!/usr/bin/env bash
# Score some datasets with the methods of ONE served model: start the server, score, stop it. Resumes.
#
#   DATASETS=pan-wvc-11-en SPLITS=test scripts/bench_server.sh qwen3.8-27b 0.80 qwen3.8-27b-judge anyjev-l0-qwen3.8-27b
#
# When the GPU is partly taken, give a smaller share, e.g. for T-Decision-9B in 20 GB:
#   MAX_LEN=8192 BATCH_TOKENS=8192 MAX_SEQS=16 DATASETS=... scripts/bench_server.sh t-decision-1-9b 0.26 t-decision-1-9b
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
. scripts/infer_env.sh
. scripts/serve_lib.sh
name=$1 util=$2; shift 2
PY="$ROOT/.venv-infer/bin/python"; RESULTS=${RESULTS:-results}; LOGDIR=${LOGDIR:-logs/bench}; mkdir -p "$LOGDIR"
ARGS=(--results "$RESULTS" --datasets "${DATASETS:?}" --splits "${SPLITS:?}"); [[ -n "${LIMIT:-}" ]] && ARGS+=(--limit "$LIMIT")
SERVER_PID=""; SHIM_PID=""
trap 'stop_pid "$SHIM_PID"; stop_pid "$SERVER_PID"' EXIT
trap 'log "interrupted"; exit 130' INT TERM

n=$("$PY" -I -m dcc_bench pending "$@" "${ARGS[@]}")
[[ "$n" == 0 ]] && { log "SKIP  $name: nothing pending for $*"; exit 0; }
log "START $name for $* on $DATASETS ($n records pending)"
start_server "$name" "$LOGDIR/server.$name.log" "$util" || exit 1
if [[ $name == openjev-fp8 ]]; then start_shim "$LOGDIR/shim.openjev.log" || exit 1; fi
"$PY" -I -m dcc_bench score "$@" "${ARGS[@]}" --url "$URL" --shim-url "http://127.0.0.1:$SHIM_PORT" >> "$LOGDIR/score.$name.log" 2>&1
status=$?
log "END   $name: status $status, $("$PY" -I -m dcc_bench pending "$@" "${ARGS[@]}") records still pending"
exit $status

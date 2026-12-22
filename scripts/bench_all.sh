#!/usr/bin/env bash
# Zero-shot benchmark of every method on dev + test of both datasets, scheduled for one shared A100 80GB.
#
#   scripts/bench_all.sh                          # full run, scores in results/, logs in logs/bench/
#   LIMIT=40 RESULTS=results/trial scripts/bench_all.sh   # quick end-to-end trial on 40 edits per split
#
# Schedule (only one vLLM server at a time; ~12 GiB of the GPU belongs to other services):
#   1. gpt-oss-safeguard-20b served at 45% of the GPU, and in parallel, in-process: baselines, toxic-bert,
#      DeBERTa NLI x2, laya, Nemotron-8B (~20 GB). The parallel lane starts only after the server is up,
#      and the next server starts only after the lane is done, so no server ever profiles memory while
#      another process is loading.
#   2. t-decision-1-9b, openjev-fp8 (+ shim), t-decision-1-27b, qwen3.8-27b (judge, AnyJev L0, thinking),
#      one after the other at 80-83% of the GPU.
# Everything resumes: rerunning skips what is already scored, and a server with nothing left is not started.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
. scripts/infer_env.sh
. scripts/serve_lib.sh
PY="$ROOT/.venv-infer/bin/python"
RESULTS=${RESULTS:-results}
LOGDIR=${LOGDIR:-logs/bench}; mkdir -p "$LOGDIR"
LIMIT_ARGS=(); [[ -n "${LIMIT:-}" ]] && LIMIT_ARGS=(--limit "$LIMIT")
SERVER_PID=""; SHIM_PID=""; LANE_PID=""

cleanup() {
  stop_pid "$SHIM_PID"; stop_pid "$SERVER_PID"
  [[ -n "$LANE_PID" ]] && { pkill -TERM -P "$LANE_PID" 2>/dev/null; kill "$LANE_PID" 2>/dev/null; }
  return 0
}
trap cleanup EXIT
trap 'log "interrupted"; exit 130' INT TERM

pending() { "$PY" -I -m dcc_bench pending "$@" --results "$RESULTS" "${LIMIT_ARGS[@]}"; }
score() { "$PY" -I -m dcc_bench score "$@" --results "$RESULTS" "${LIMIT_ARGS[@]}" --url "$URL" --shim-url "http://127.0.0.1:$SHIM_PORT"; }

serve() {  # serve NAME [UTIL]: up to 3 attempts
  for attempt in 1 2 3; do
    start_server "$1" "$LOGDIR/server.$1.log" "${2:-}" && return 0
    log "server $1 failed (attempt $attempt), GPU used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); retry in 60s"
    sleep 60
  done
  return 1
}

unserve() { stop_pid "$SHIM_PID"; SHIM_PID=""; stop_pid "$SERVER_PID"; SERVER_PID=""; sleep 5; }

# serve_and_score NAME UTIL METHOD...: skip if nothing is pending; one retry of the whole block if scoring fails
serve_and_score() {
  local name=$1 util=$2; shift 2
  local n; n=$(pending "$@")
  if [[ "$n" == 0 ]]; then log "SKIP  $name: nothing pending for $*"; return 0; fi
  for round in 1 2; do
    log "START $name for $* ($n records pending, round $round)"
    serve "$name" "$util" || { log "GIVE UP $name: server would not start"; return 1; }
    if [[ $name == openjev-fp8 ]]; then start_shim "$LOGDIR/shim.openjev.log" || { unserve; continue; }; fi
    score "$@" >> "$LOGDIR/score.$name.log" 2>&1
    local st=$?
    unserve
    n=$(pending "$@")
    [[ $st == 0 && "$n" == 0 ]] && { log "DONE  $name"; return 0; }
    log "scoring on $name ended with status $st, $n records still pending"
  done
  return 1
}

LOCAL_METHODS=(all-positive has-deletion deleted-share toxic-bert deberta-nli-zeroshot deberta-nli-contradiction laya nemotron-3.5-decision-8b)
overall=0
t_start=$(date +%s)
log "bench start: results=$RESULTS limit=${LIMIT:-none}"

# ---- stage 1: gpt-oss-safeguard-20b server + in-process lane in parallel
SG=(gpt-oss-safeguard-20b-direct gpt-oss-safeguard-20b-reason)
n_sg=$(pending "${SG[@]}"); n_local=$(pending "${LOCAL_METHODS[@]}")
if [[ "$n_sg" != 0 ]]; then
  log "START gpt-oss-safeguard-20b for ${SG[*]} ($n_sg pending); local lane ($n_local pending) runs alongside"
  if serve gpt-oss-safeguard-20b 0.45; then
    if [[ "$n_local" != 0 ]]; then
      ( score "${LOCAL_METHODS[@]}" >> "$LOGDIR/score.local.log" 2>&1 ) &
      LANE_PID=$!
    fi
    score "${SG[@]}" >> "$LOGDIR/score.gpt-oss-safeguard-20b.log" 2>&1 || overall=1
    unserve
  else
    overall=1
  fi
fi
if [[ -n "$LANE_PID" ]]; then
  wait "$LANE_PID" || { log "local lane failed, see $LOGDIR/score.local.log"; overall=1; }
  LANE_PID=""
fi
# anything left (stage-1 server failed, or a retry): local lane alone, then safeguard alone
[[ "$(pending "${LOCAL_METHODS[@]}")" != 0 ]] && { score "${LOCAL_METHODS[@]}" >> "$LOGDIR/score.local.log" 2>&1 || overall=1; }
serve_and_score gpt-oss-safeguard-20b 0.80 "${SG[@]}" || overall=1

# ---- stage 2: the large servers, one at a time
serve_and_score t-decision-1-9b 0.80 t-decision-1-9b || overall=1
serve_and_score openjev-fp8 0.80 openjev-fp8 || overall=1
serve_and_score t-decision-1-27b 0.83 t-decision-1-27b || overall=1
serve_and_score qwen3.8-27b 0.80 qwen3.8-27b-judge anyjev-l0-qwen3.8-27b ${QWEN_THINK:-qwen3.8-27b-think} || overall=1

log "scoring finished in $(( ($(date +%s) - t_start) / 60 )) min, status $overall; building report"
"$PY" -I -m dcc_bench report --results "$RESULTS" "${LIMIT_ARGS[@]}" > "$LOGDIR/report.$(basename "$RESULTS").md" 2>&1 || overall=1
log "report: $RESULTS/summary.md"
exit $overall

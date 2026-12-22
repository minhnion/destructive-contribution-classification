#!/usr/bin/env bash
# Download the pinned model checkpoints listed in scripts/models.tsv into models/<name>/.
# Usage: scripts/download_models.sh [name ...]   (no args = all). Re-running resumes/skips finished files.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF="$ROOT/.venv/bin/hf"
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
status=0
while IFS=$'\t' read -r name repo rev role license filters; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  if [[ $# -gt 0 && ! " $* " == *" $name "* ]]; then continue; fi
  dest="$ROOT/models/$name"
  log "START $name ($repo@${rev:0:10})"
  start=$(date +%s)
  # shellcheck disable=SC2086  # filters are intentionally word-split into --include/--exclude args
  if "$HF" download "$repo" --revision "$rev" --local-dir "$dest" --max-workers 8 $filters > "$ROOT/logs/download_models.$name.log" 2>&1; then
    secs=$(( $(date +%s) - start )); size=$(du -sb "$dest" | cut -f1)
    log "DONE  $name $(numfmt --to=iec "$size") in ${secs}s ($(numfmt --to=iec $(( size / (secs > 0 ? secs : 1) )))/s)"
  else
    log "FAIL  $name (see logs/download_models.$name.log)"; status=1
  fi
done < "$ROOT/scripts/models.tsv"
log "all done status=$status"
exit $status

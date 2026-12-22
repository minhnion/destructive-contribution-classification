#!/usr/bin/env bash
# Normalize the raw datasets into data/processed/ and validate the outputs.
# Usage: scripts/normalize_all.sh [workers]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
WORKERS="${1:-16}"
RAW="$ROOT/data/raw"
OUT="$ROOT/data/processed"
LOGS="$ROOT/logs"
mkdir -p "$OUT" "$LOGS"

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

log "unit tests"
"$PY" -I -m pytest -o addopts="" -q "$ROOT/tests"

log "normalize hellofresh-wiki"
"$PY" -I -m dcc_data hellofresh \
  --raw "$RAW/hellofresh/wiki_input_data" --out "$OUT/hellofresh-wiki" > "$LOGS/hellofresh-wiki.stats.json"

log "normalize pan-wvc-10 (workers=$WORKERS)"
"$PY" -I -m dcc_data pan --workers "$WORKERS" --progress-every 2000 \
  --raw "$RAW/pan-wvc-10/pan-wikipedia-vandalism-corpus-2010" --out "$OUT/pan-wvc-10" > "$LOGS/pan-wvc-10.stats.json"

log "normalize pan-wvc-11-en (held-out test set; edits already in pan-wvc-10 are dropped)"
"$PY" -I -m dcc_data pan11 --workers "$WORKERS" --exclude "$OUT/pan-wvc-10/all.jsonl" \
  --raw "$RAW/pan-wvc-11/pan-wikipedia-vandalism-corpus-2011" --out "$OUT/pan-wvc-11-en" > "$LOGS/pan-wvc-11-en.stats.json"

log "validate hellofresh-wiki (train/dev must not share articles; May test is temporal)"
"$PY" -I -m dcc_data validate "$OUT/hellofresh-wiki" --group-field title --disjoint-splits train,dev \
  > "$LOGS/hellofresh-wiki.validate.json"

log "validate pan-wvc-10 (no article in two splits)"
"$PY" -I -m dcc_data validate "$OUT/pan-wvc-10" --group-field meta.article_id \
  > "$LOGS/pan-wvc-10.validate.json"

log "validate pan-wvc-11-en"
"$PY" -I -m dcc_data validate "$OUT/pan-wvc-11-en" --group-field meta.article_id \
  > "$LOGS/pan-wvc-11-en.validate.json"

log "all done"

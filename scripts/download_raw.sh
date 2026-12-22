#!/usr/bin/env bash
# Download the raw benchmark datasets into data/raw/ and write data/raw/MANIFEST.tsv.
#   1. PAN-WVC-10 (Zenodo record 3341488, CC BY 4.0)
#   2. PAN-WVC-11, English part (Zenodo record 3342157, CC BY 4.0)
#   3. HelloFresh Wikipedia edits (github.com/fratim/HelloFresh, pinned commit)
# The wiki-2026-12 dataset is not downloaded here: see scripts/fetch_wiki_recent.py.
# Raw files are untrusted data: they are only downloaded and unzipped here, never executed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
MANIFEST="$RAW/MANIFEST.tsv"

PAN_URL="https://zenodo.org/api/records/3341488/files/pan-wikipedia-vandalism-corpus-2010.zip/content"
PAN_MD5="" # filled from the Zenodo API below
PAN11_URL="https://zenodo.org/api/records/3342157/files/pan-wikipedia-vandalism-corpus-2011.zip/content"
PAN11_MD5="926089315581b133be244e3e6dcca28c"
HF_COMMIT="40418623699b712e5f42ceb5a583ed6079b80618"
HF_BASE="https://raw.githubusercontent.com/fratim/HelloFresh/$HF_COMMIT"
HF_FILES=(
  wiki_all_kept_Feb_March_24.csv wiki_all_reverted_Feb_March_24.csv
  wiki_all_kept_April_24.csv     wiki_all_reverted_April_24.csv
  wiki_all_kept_May_24.csv       wiki_all_reverted_May_24.csv
)

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

fetch() { # url dest
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then log "exists, skip: ${dest#"$ROOT"/}"; return; fi
  log "downloading ${dest#"$ROOT"/}"
  curl -fL --retry 3 --retry-delay 5 --max-time 3600 -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

manifest_row() { # dataset path url license
  local sha size
  sha=$(sha256sum "$2" | cut -d' ' -f1)
  size=$(stat -c %s "$2")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "${2#"$RAW"/}" "$size" "$sha" "$3" "$4" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$MANIFEST"
}

mkdir -p "$RAW/pan-wvc-10" "$RAW/pan-wvc-11" "$RAW/hellofresh/wiki_input_data"
printf 'dataset\tpath\tbytes\tsha256\tsource_url\tlicense\tdownloaded_utc\n' > "$MANIFEST"

# ---- 1. PAN-WVC-10 -------------------------------------------------------
PAN_ZIP="$RAW/pan-wvc-10/pan-wikipedia-vandalism-corpus-2010.zip"
PAN_MD5=$(curl -fsS --max-time 60 "https://zenodo.org/api/records/3341488" \
  | python3 -I -c "import json,sys; f=json.load(sys.stdin)['files'][0]; print(f['checksum'].split(':',1)[1])")
fetch "$PAN_URL" "$PAN_ZIP"
log "verifying md5 against Zenodo ($PAN_MD5)"
echo "$PAN_MD5  $PAN_ZIP" | md5sum -c --quiet -
manifest_row pan-wvc-10 "$PAN_ZIP" "$PAN_URL" "CC-BY-4.0 (Zenodo record 3341488)"
if [[ ! -d "$RAW/pan-wvc-10/pan-wikipedia-vandalism-corpus-2010" ]]; then
  log "unzipping PAN-WVC-10"
  unzip -q "$PAN_ZIP" -d "$RAW/pan-wvc-10"
fi
log "PAN-WVC-10 revision files: $(find "$RAW/pan-wvc-10/pan-wikipedia-vandalism-corpus-2010/article-revisions" -type f | wc -l)"

# ---- 2. PAN-WVC-11 (English part) ----------------------------------------
PAN11_ZIP="$RAW/pan-wvc-11/pan-wikipedia-vandalism-corpus-2011.zip"
fetch "$PAN11_URL" "$PAN11_ZIP"
echo "$PAN11_MD5  $PAN11_ZIP" | md5sum -c --quiet -
manifest_row pan-wvc-11-en "$PAN11_ZIP" "$PAN11_URL" "CC-BY-4.0 (Zenodo record 3342157)"
if [[ ! -d "$RAW/pan-wvc-11/pan-wikipedia-vandalism-corpus-2011" ]]; then
  log "unzipping the English part of PAN-WVC-11"
  unzip -q "$PAN11_ZIP" '*/edits-en.csv' '*/article-revisions-en/*' -d "$RAW/pan-wvc-11"
fi

# ---- 3. HelloFresh Wikipedia edits ---------------------------------------
for f in "${HF_FILES[@]}"; do
  fetch "$HF_BASE/wiki_input_data/$f" "$RAW/hellofresh/wiki_input_data/$f"
  manifest_row hellofresh-wiki "$RAW/hellofresh/wiki_input_data/$f" "$HF_BASE/wiki_input_data/$f" \
    "no LICENSE file in repo; Wikipedia text is CC BY-SA 4.0"
done
# Reference copy of the authors' loader (kept as text for provenance, never run).
fetch "$HF_BASE/prepare_wiki_data.py" "$RAW/hellofresh/prepare_wiki_data.py.txt"

log "done; manifest at ${MANIFEST#"$ROOT"/}"

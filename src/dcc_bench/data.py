"""Evaluation sets: the dev and test splits of the normalized datasets, text track only."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("DCC_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
DATASETS = ("pan-wvc-10", "hellofresh-wiki")
SPLITS = ("dev", "test")
# Test-only datasets: thresholds and score combinations come from another dataset's dev split.
DEV_FROM = {"pan-wvc-11-en": "pan-wvc-10", "wiki-2026-12": "pan-wvc-10"}
FIXED_SUBSET = {"pan-wvc-11-en": 4000}  # of 8,252 test edits, to bound GPU time


def is_text_track(rec: dict) -> bool:
    """Edits whose plain-text change is empty (only markup changed) are left out: a text classifier
    has nothing to read in them (PAN: 17% of edits, of which 0.7% are vandalism)."""
    return "empty_change" not in (rec.get("quality_flags") or [])


def load_split(dataset: str, split: str, data_dir: Path | None = None, text_track: bool = True, full: bool = False) -> list[dict]:
    """The evaluation records of one split. Test splits listed in FIXED_SUBSET are cut to a fixed subset unless `full`."""
    path = Path(data_dir or DATA) / dataset / f"{split}.jsonl"
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    rows = [r for r in rows if is_text_track(r)] if text_track else rows
    return rows if full or split != "test" else subsample(rows, FIXED_SUBSET.get(dataset))


def subsample(records: list[dict], limit: int | None) -> list[dict]:
    """A fixed pseudo-random subset (ordered by a hash of the id), the same on every run."""
    if not limit or limit >= len(records):
        return records
    return sorted(records, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())[:limit]


def model_revisions() -> dict[str, str]:
    """name -> pinned revision, from scripts/models.tsv."""
    out = {}
    tsv = ROOT / "scripts" / "models.tsv"
    if tsv.exists():
        for line in tsv.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and not line.startswith("#") and parts[0] != "name":
                out[parts[0]] = parts[2]
    return out

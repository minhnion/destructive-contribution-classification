"""Append-only score files, one per (method, dataset, split), so a run can stop and resume.

results/scores/<method>/config.json          what produced the scores (model, revision, prompt version...)
results/scores/<method>/<dataset>.<split>.jsonl   {"id", "label", "score", "raw", "error"} per line
results/scores/<method>/runs.jsonl           timing of every run
A later line for the same id replaces an earlier one (used when failed rows are retried).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Iterable


class ConfigMismatch(RuntimeError):
    pass


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def read_scores(path: Path) -> dict[str, dict]:
    """id -> row of one score file; the last line per id wins, torn lines are skipped, null scores are NaN."""
    out: dict[str, dict] = {}
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("score") is None:
                row["score"] = math.nan
            out[row["id"]] = row
    return out


class ScoreStore:
    def __init__(self, root: Path, config: dict, fresh: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        meta = self.root / "config.json"
        digest = config_hash(config)
        if fresh:
            for p in self.root.glob("*.jsonl"):
                p.unlink()
            meta.unlink(missing_ok=True)
        if meta.exists():
            old = json.loads(meta.read_text())
            if old["hash"] != digest:
                raise ConfigMismatch(
                    f"{self.root} holds scores made with another config ({old['config']}); "
                    f"rerun with --fresh to discard them")
        else:
            meta.write_text(json.dumps({"hash": digest, "config": config}, indent=1, default=str))
        self.config = config

    def path(self, dataset: str, split: str) -> Path:
        return self.root / f"{dataset}.{split}.jsonl"

    def append(self, dataset: str, split: str, rows: Iterable[dict]) -> None:
        p = self.path(dataset, split)
        needs_newline = p.exists() and p.stat().st_size > 0 and not p.read_bytes().endswith(b"\n")
        with open(p, "a", encoding="utf-8") as fh:
            if needs_newline:  # a torn line from a crash must not swallow the next record
                fh.write("\n")
            for row in rows:
                fh.write(json.dumps(_clean(row), ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()

    def load(self, dataset: str, split: str) -> dict[str, dict]:
        return read_scores(self.path(dataset, split))

    def done_ids(self, dataset: str, split: str, include_errors: bool = False) -> set[str]:
        return {i for i, r in self.load(dataset, split).items() if include_errors or not r.get("error")}

    def log_run(self, info: dict) -> None:
        with open(self.root / "runs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_clean({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **info})) + "\n")

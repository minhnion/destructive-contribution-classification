"""Write normalized records, dropped rows and summary statistics."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .schema import SPLITS, validate_record


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def summarize(records: list[dict[str, Any]], dropped: list[dict[str, Any]]) -> dict[str, Any]:
    def labels(rows):
        c = Counter(str(r["label"]) for r in rows)
        return {k: c[k] for k in sorted(c)}

    by_split = {s: [r for r in records if r["split"] == s] for s in sorted(SPLITS)}
    flags = Counter(f for r in records for f in r["quality_flags"])
    return {
        "n_records": len(records),
        "n_dropped": len(dropped),
        "label_counts": labels(records),
        "splits": {s: {"n": len(rs), "label_counts": labels(rs)} for s, rs in by_split.items()},
        "dropped_reasons": dict(Counter(d["reason"] for d in dropped).most_common()),
        "quality_flags": dict(flags.most_common()),
    }


def write_outputs(records: list[dict[str, Any]], dropped: list[dict[str, Any]], out_dir: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        validate_record(rec)
    _write_jsonl(out_dir / "all.jsonl", records)
    for split in sorted(SPLITS):
        _write_jsonl(out_dir / f"{split}.jsonl", (r for r in records if r["split"] == split))
    _write_jsonl(out_dir / "dropped.jsonl", dropped)
    stats = summarize(records, dropped)
    if extra:
        stats.update(extra)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)
    return stats

"""Invariant checks on a normalized output directory."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .schema import SPLITS, SchemaError, validate_record

MAX_ERRORS = 50


def _field(rec: dict[str, Any], path: str) -> Any:
    value: Any = rec
    for key in path.split("."):
        value = value[key]
    return value


def validate_output_dir(out_dir: Path, group_field: str, disjoint_splits: tuple[str, ...] = tuple(sorted(SPLITS))) -> dict[str, Any]:
    out_dir = Path(out_dir)
    errors: list[str] = []

    def err(msg: str) -> None:
        if len(errors) < MAX_ERRORS:
            errors.append(msg)

    ids: Counter = Counter()
    split_of_id: dict[str, str] = {}
    groups: dict[Any, set[str]] = defaultdict(set)
    labels: Counter = Counter()
    n = 0
    with open(out_dir / "all.jsonl", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            n += 1
            try:
                rec = json.loads(line)
                validate_record(rec)
            except (json.JSONDecodeError, SchemaError) as exc:
                err(f"all.jsonl line {lineno}: {exc}")
                continue
            ids[rec["id"]] += 1
            split_of_id[rec["id"]] = rec["split"]
            labels[(rec["split"], rec["label"])] += 1
            if rec["split"] in disjoint_splits:
                groups[_field(rec, group_field)].add(rec["split"])
    for rid, count in ids.items():
        if count > 1:
            err(f"duplicate id {rid} ({count}x)")
    leaking = {g: s for g, s in groups.items() if len(s) > 1}
    for g, s in list(leaking.items())[:10]:
        err(f"group leak: {group_field}={g!r} appears in {sorted(s)}")

    for split in sorted(SPLITS):
        path = out_dir / f"{split}.jsonl"
        expected = {i for i, s in split_of_id.items() if s == split}
        with open(path, encoding="utf-8") as fh:
            found = {json.loads(line)["id"] for line in fh if line.strip()}
        if found != expected:
            err(f"{path.name}: {len(found)} ids, expected {len(expected)} from all.jsonl")

    return {
        "ok": not errors,
        "errors": errors,
        "n_records": n,
        "n_groups": len(groups),
        "n_leaking_groups": len(leaking),
        "split_label_counts": {f"{s}/{lab}": c for (s, lab), c in sorted(labels.items())},
    }

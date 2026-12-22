"""Shared record schema for (before, after) edit-classification data.

label = 1 means destructive (PAN: vandalism, HelloFresh: reverted, wiki-2026-12: labelled by reading), 0 means not.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

LABEL_SOURCES = {"human_majority", "revert_proxy", "llm_annotator"}
SPLITS = {"train", "dev", "test"}
FIELDS = (
    "id", "source", "title", "section", "before", "after", "changes", "context",
    "label", "label_raw", "label_source", "label_confidence", "timestamp", "split",
    "quality_flags", "n_chars_before", "n_chars_after", "meta",
)
_NON_WORD = re.compile(r"[\W_]+")


class SchemaError(ValueError):
    pass


def _norm(text: str) -> str:
    return _NON_WORD.sub("", text.casefold())


def _join(changes: list[dict[str, str]], side: str) -> str:
    return "\n".join(c[side] for c in changes if c[side])


def build_record(
    *,
    source: str,
    edit_id: str,
    title: str,
    section: str | None,
    changes: Iterable[tuple[str, str]],
    context: str,
    label: int,
    label_raw: str,
    label_source: str,
    label_confidence: float | None,
    timestamp: str,
    split: str,
    meta: dict[str, Any],
    extra_flags: Iterable[str] = (),
) -> dict[str, Any]:
    pairs = [{"before": b.strip(), "after": a.strip()} for b, a in changes]
    pairs = [p for p in pairs if p["before"] or p["after"]]
    before, after = _join(pairs, "before"), _join(pairs, "after")
    flags = set(extra_flags)
    if not pairs:
        flags.add("empty_change")
    elif _norm(before) == _norm(after):
        flags.add("trivial_change")
    return {
        "id": f"{source}:{edit_id}",
        "source": source,
        "title": title,
        "section": section,
        "before": before,
        "after": after,
        "changes": pairs,
        "context": context,
        "label": label,
        "label_raw": label_raw,
        "label_source": label_source,
        "label_confidence": label_confidence,
        "timestamp": timestamp,
        "split": split,
        "quality_flags": sorted(flags),
        "n_chars_before": len(before),
        "n_chars_after": len(after),
        "meta": meta,
    }


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaError(msg)


def validate_record(rec: dict[str, Any]) -> None:
    missing = [f for f in FIELDS if f not in rec]
    _require(not missing, f"missing fields: {missing}")
    for f in ("id", "source", "title", "before", "after", "context", "label_raw", "timestamp"):
        _require(isinstance(rec[f], str), f"{f} must be str")
    _require(rec["section"] is None or isinstance(rec["section"], str), "section must be str or None")
    _require(rec["id"].startswith(rec["source"] + ":"), "id must start with '<source>:'")
    _require(type(rec["label"]) is int and rec["label"] in (0, 1), "label must be int 0 or 1")
    _require(rec["label_source"] in LABEL_SOURCES, f"label_source must be one of {sorted(LABEL_SOURCES)}")
    conf = rec["label_confidence"]
    _require(conf is None or (type(conf) in (int, float) and 0.0 <= conf <= 1.0), "label_confidence must be None or in [0, 1]")
    _require(rec["split"] in SPLITS, f"split must be one of {sorted(SPLITS)}")
    changes = rec["changes"]
    _require(isinstance(changes, list), "changes must be a list")
    for c in changes:
        _require(isinstance(c, dict) and set(c) == {"before", "after"}, "each change must have exactly before/after")
        _require(isinstance(c["before"], str) and isinstance(c["after"], str), "change sides must be str")
    _require(rec["before"] == _join(changes, "before"), "before is inconsistent with changes")
    _require(rec["after"] == _join(changes, "after"), "after is inconsistent with changes")
    _require(isinstance(rec["quality_flags"], list) and all(isinstance(x, str) for x in rec["quality_flags"]), "quality_flags must be list[str]")
    _require(rec["n_chars_before"] == len(rec["before"]) and rec["n_chars_after"] == len(rec["after"]), "length fields inconsistent")
    _require(isinstance(rec["meta"], dict), "meta must be a dict")

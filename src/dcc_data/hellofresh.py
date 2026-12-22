"""HelloFresh Wikipedia edits (Franzmeyer et al., Findings ACL 2024) -> shared schema.

Raw files: wiki_all_{kept,reverted}_{Feb_March,April,May}_24.csv from github.com/fratim/HelloFresh.
Change text is converted to plain text (raw text kept in meta.changes_markup).
Label: reverted -> 1 (destructive, revert proxy), kept -> 0.
Split: May 2024 -> test (temporal hold-out); Feb-Apr -> train/dev by article (90/10).
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .io import write_outputs
from .schema import build_record
from .splits import assign_split
from .wikitext import to_plain

SOURCE = "hellofresh-wiki"
DEV_SALT = "hellofresh-dev-v1"
PERIODS = {"Feb_March": "2024-02/03", "April": "2024-04", "May": "2024-05"}
TEST_PERIOD = "2024-05"
FILES = [(f"wiki_all_{kind}_{p}_24.csv", kind, period) for p, period in PERIODS.items() for kind in ("kept", "reverted")]
NON_ARTICLE_NAMESPACES = {
    ns.casefold()
    for base in ("User", "Wikipedia", "File", "Image", "MediaWiki", "Template", "Help", "Category",
                 "Portal", "Draft", "TimedText", "Module", "Book", "Education Program", "Gadget",
                 "Gadget definition", "Event", "Topic")
    for ns in (base, f"{base} talk")
} | {"talk", "special", "media", "wp", "wt", "project", "project talk"}


def normalize_title(raw: str) -> tuple[str, str | None]:
    page, _, fragment = unquote(raw).partition("#")
    section = fragment.replace("_", " ").strip() or None
    return page.replace("_", " ").strip(), section


def _is_article(title: str) -> bool:
    prefix, sep, _ = title.partition(":")
    return not sep or prefix.strip().casefold() not in NON_ARTICLE_NAMESPACES


def _str_list(text: str) -> list[str]:
    value = ast.literal_eval(text)
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError("expected list[str]")
    return value


def _parse_row(row: dict[str, str], kind: str, period: str, source_file: str) -> dict[str, Any]:
    """Return a candidate record, or a dict with a 'reason' key if the row is dropped."""
    title, fragment = normalize_title(row["title"])
    base = {"source_file": source_file, "revid": row.get("revid"), "title": title}
    if not _is_article(title):
        return {**base, "reason": "non_article_namespace"}
    try:
        revid, old_revid = int(row["revid"]), int(row["old_revid"])
        olds, news = _str_list(row["all_deleted"]), _str_list(row["all_added"])
        paragraph = _str_list(row["paragraph"])
        if len(olds) != len(news):
            raise ValueError("all_deleted/all_added length mismatch")
    except (ValueError, SyntaxError, KeyError, MemoryError, RecursionError):
        return {**base, "reason": "malformed_row"}
    split = "test" if period == TEST_PERIOD else assign_split(title, salt=DEV_SALT, ratios=(0.9, 0.1, 0.0))
    # Change text is partially cleaned wikitext (citation templates, external links remain);
    # convert it like PAN so both sources share one plain-text representation.
    raw_pairs = list(zip(olds, news))
    plain = [(to_plain(b), to_plain(a)) for b, a in raw_pairs]
    visible = [(b, a) for b, a in plain if b != a]
    return build_record(
        source=SOURCE,
        edit_id=str(revid),
        title=title,
        section=(row.get("headings") or "").strip() or fragment,
        changes=visible,
        context="",
        label=1 if kind == "reverted" else 0,
        label_raw=kind,
        label_source="revert_proxy",
        label_confidence=None,
        timestamp=row["timestamp"],
        split=split,
        meta={
            "revid": revid,
            "old_revid": old_revid,
            "url": row.get("url", ""),
            "period": period,
            "num_changes": int(row["num_changes"]) if row.get("num_changes", "").isdigit() else len(olds),
            "protected": row.get("protected") == "True",
            "focus_before": row.get("deleted", ""),
            "focus_after": row.get("added", ""),
            "section_text": " ".join(paragraph).strip(),
            "source_file": source_file,
            "changes_markup": [{"before": b, "after": a} for b, a in raw_pairs],
        },
        extra_flags=["markup_only"] if raw_pairs and not visible else [],
    )


def load_hellofresh(raw_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    csv.field_size_limit(1 << 30)
    candidates, dropped = [], []
    for name, kind, period in FILES:
        with open(Path(raw_dir) / name, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                parsed = _parse_row(row, kind, period, name)
                (dropped if "reason" in parsed else candidates).append(parsed)

    by_revid: dict[int, list[dict[str, Any]]] = {}
    for rec in candidates:
        by_revid.setdefault(rec["meta"]["revid"], []).append(rec)
    records = []
    for revid, group in by_revid.items():
        drop_as = lambda rec, reason: {"source_file": rec["meta"]["source_file"], "revid": str(revid), "title": rec["title"], "reason": reason}
        if len({r["label"] for r in group}) > 1:
            dropped.extend(drop_as(r, "label_conflict") for r in group)
            continue
        records.append(group[0])
        dropped.extend(drop_as(r, "duplicate") for r in group[1:])
    return records, dropped


def normalize_hellofresh(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    records, dropped = load_hellofresh(raw_dir)
    return write_outputs(records, dropped, out_dir, extra={"source": SOURCE, "raw_dir": str(raw_dir)})

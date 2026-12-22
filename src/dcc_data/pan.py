"""PAN-WVC-10 (Potthast, SIGIR 2010) -> shared schema.

Raw layout: edits.csv, gold-annotations.csv, article-revisions/partN/<revid>.txt (wikitext).
Each edit = (old revision, new revision). The two wikitexts are diffed line by line;
each hunk becomes one plain-text change pair, the raw wikitext hunks are kept in
meta.changes_markup. Label: vandalism -> 1, regular -> 0 (crowd majority, 91 edits
adjudicated manually by the corpus authors). Split: 80/10/10 grouped by article id.
Editor names / IPs and edit comments are not carried over.

The English part of PAN-WVC-11 (same authors, same labelling) is read by normalize_pan11 as a held-out test set.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterable, TextIO

from .diffing import Hunk, line_hunks
from .io import write_outputs
from .schema import build_record
from .splits import assign_split
from .wikitext import heading_before, to_plain

SOURCE = "pan-wvc-10"
SPLIT_SALT = "pan-wvc-10-v1"
SOURCE_11 = "pan-wvc-11-en"
CONTEXT_WINDOW = 5


def _read_lines(path: str) -> list[str]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read().replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _nearest_prose(lines: list[str], indices) -> str:
    for i in indices:
        if 0 <= i < len(lines):
            text = to_plain(lines[i])
            if text:
                return text
    return ""


def _section(old_lines: list[str], hunk: Hunk) -> str | None:
    idx = hunk.old_start if hunk.old else hunk.old_start - 1
    return heading_before(old_lines, idx) if idx >= 0 else None


def _context(old_lines: list[str], first: Hunk, last: Hunk) -> str:
    start, end = first.old_start, last.old_start + len(last.old)
    parts = [
        _nearest_prose(old_lines, range(start - 1, start - 1 - CONTEXT_WINDOW, -1)),
        _nearest_prose(old_lines, range(end, end + CONTEXT_WINDOW)),
    ]
    return "\n".join(p for p in parts if p)


def _process(task: tuple[dict[str, str], dict[str, str], str, str, str]) -> dict[str, Any]:
    edit, gold, old_path, new_path, source = task
    old_lines, new_lines = _read_lines(old_path), _read_lines(new_path)
    hunks = line_hunks(old_lines, new_lines)
    plain = [(to_plain("\n".join(h.old)), to_plain("\n".join(h.new))) for h in hunks]
    visible = [(b, a) for b, a in plain if b != a]
    agree, total = int(gold["annotators"]), int(gold["totalannotators"])
    manual = agree / total <= 0.5
    flags = []
    if hunks and not visible:
        flags.append("markup_only")
    if not hunks:
        flags.append("identical_revisions")
    if manual:
        flags.append("low_agreement")
    article_id = int(edit["articleid"])
    return build_record(
        source=source,
        edit_id=edit["editid"],
        title=edit["articletitle"],
        section=_section(old_lines, hunks[0]) if hunks else None,
        changes=visible,
        context=_context(old_lines, hunks[0], hunks[-1]) if hunks else "",
        label=1 if gold["class"] == "vandalism" else 0,
        label_raw=gold["class"],
        label_source="human_majority",
        label_confidence=round(agree / total, 4),
        timestamp=edit["edittime"],
        # WVC-11 is a held-out test set only; thresholds and combinations are fitted on WVC-10
        split="test" if source == SOURCE_11 else assign_split(str(article_id), salt=SPLIT_SALT),
        meta={
            "editid": int(edit["editid"]),
            "article_id": article_id,
            "old_revid": int(edit["oldrevisionid"]),
            "new_revid": int(edit["newrevisionid"]),
            "diff_url": edit["diffurl"],
            "n_annotators_agree": agree,
            "n_annotators_total": total,
            "manual_adjudication": manual,
            "n_hunks": len(hunks),
            "changes_markup": [{"before": "\n".join(h.old), "after": "\n".join(h.new)} for h in hunks],
        },
        extra_flags=flags,
    )


def _revision_index(base: Path) -> dict[str, str]:
    index = {}
    for part in os.listdir(base):
        for name in os.listdir(base / part):
            if name.endswith(".txt"):
                index[name[:-4]] = str(base / part / name)
    return index


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _run(tasks: list[tuple], workers: int, progress_every: int, log: TextIO) -> list[dict[str, Any]]:
    records, total, started = [], len(tasks), time.time()

    def report(done: int) -> None:
        elapsed = time.time() - started
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else 0.0
        print(f"[pan] processed {done}/{total} ({rate:.0f} edits/s, eta {eta:.0f}s)", file=log, flush=True)

    if workers > 1:
        with Pool(workers) as pool:
            for rec in pool.imap(_process, tasks, chunksize=64):
                records.append(rec)
                if len(records) % progress_every == 0:
                    report(len(records))
    else:
        for task in tasks:
            records.append(_process(task))
            if len(records) % progress_every == 0:
                report(len(records))
    if total % progress_every:
        report(len(records))
    records.sort(key=lambda r: r["meta"]["editid"])
    return records


def _tasks(edits, gold, revisions, source, exclude_new_revids=frozenset()):
    tasks, dropped = [], []
    for e in edits:
        base = {"editid": int(e["editid"]), "title": e["articletitle"]}
        if int(e["newrevisionid"]) in exclude_new_revids:
            dropped.append({**base, "reason": "also_in_pan_wvc_10"})
        elif e["editid"] not in gold:
            dropped.append({**base, "reason": "missing_label"})
        elif e["oldrevisionid"] not in revisions or e["newrevisionid"] not in revisions:
            dropped.append({**base, "reason": "missing_revision"})
        else:
            tasks.append((e, gold[e["editid"]], revisions[e["oldrevisionid"]], revisions[e["newrevisionid"]], source))
    dropped.sort(key=lambda d: d["editid"])
    return tasks, dropped


def load_pan(root: Path, workers: int = 1, progress_every: int = 2000, log: TextIO | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = Path(root)
    gold = {g["editid"]: g for g in _read_csv(root / "gold-annotations.csv")}
    tasks, dropped = _tasks(_read_csv(root / "edits.csv"), gold, _revision_index(root / "article-revisions"), SOURCE)
    return _run(tasks, workers, progress_every, log or sys.stderr), dropped


def normalize_pan(root: Path, out_dir: Path, workers: int = 1, progress_every: int = 2000, log: TextIO | None = None) -> dict[str, Any]:
    records, dropped = load_pan(root, workers=workers, progress_every=progress_every, log=log)
    return write_outputs(records, dropped, out_dir, extra={"source": SOURCE, "raw_dir": str(root)})


def normalize_pan11(root: Path, out_dir: Path, workers: int = 1, progress_every: int = 2000, log: TextIO | None = None,
                    exclude_new_revids: Iterable[int] = ()) -> dict[str, Any]:
    """English part of PAN-WVC-11: edit and label share one CSV. Edits already in WVC-10 are dropped."""
    root = Path(root)
    edits = _read_csv(root / "edits-en.csv")
    tasks, dropped = _tasks(edits, {e["editid"]: e for e in edits}, _revision_index(root / "article-revisions-en"),
                            SOURCE_11, frozenset(exclude_new_revids))
    records = _run(tasks, workers, progress_every, log or sys.stderr)
    return write_outputs(records, dropped, out_dir, extra={"source": SOURCE_11, "raw_dir": str(root)})

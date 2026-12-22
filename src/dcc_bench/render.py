"""Turn one normalized edit record into the text every model sees.

All methods read the same rendering, so differences between methods come from the models, not from
how the edit was shown to them. The rendering has a fixed budget per field (head and tail are kept,
the middle is cut) so that a 300k-character edit still fits a 16k-token context.
"""

from __future__ import annotations

import difflib
from typing import Iterable

RENDER_VERSION = "r1"

MAX_BEFORE = 2500
MAX_AFTER = 2500
MAX_DIFF = 1500
MAX_CONTEXT = 600
MAX_DIFF_WORDS = 5000  # per side; longer sides are cut before diffing to bound difflib's run time
ELLIPSIS = " … "
CUT = " […] "


def truncate_middle(text: str, max_chars: int) -> str:
    """Keep the first and last part of `text`, cutting the middle, so that the result is at most
    `max_chars` characters plus the cut marker."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head].rstrip() + CUT + text[-tail:].lstrip()


def _opcodes(a: list[str], b: list[str]):
    # autojunk speeds up long sequences; for short ones it would hide frequent words such as "the"
    return difflib.SequenceMatcher(None, a, b, autojunk=max(len(a), len(b)) > 2000).get_opcodes()


def _sides(change: dict) -> tuple[list[str], list[str]]:
    return (change.get("before") or "").split()[:MAX_DIFF_WORDS], (change.get("after") or "").split()[:MAX_DIFF_WORDS]


def _hunk_summary(a: list[str], b: list[str], context_words: int) -> str:
    ops = _opcodes(a, b)
    parts: list[str] = []
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag == "equal":
            words = a[i1:i2]
            first, last = k == 0, k == len(ops) - 1
            if first and last:
                continue
            if first:
                keep = words[-context_words:] if context_words else []
                parts.append(("… " if len(words) > len(keep) else "") + " ".join(keep))
            elif last:
                keep = words[:context_words] if context_words else []
                parts.append(" ".join(keep) + (" …" if len(words) > len(keep) else ""))
            elif len(words) > 2 * context_words:
                parts.append(" ".join(words[:context_words]) + ELLIPSIS + " ".join(words[-context_words:]))
            else:
                parts.append(" ".join(words))
            continue
        if tag in ("replace", "delete"):
            parts.append("[-" + " ".join(a[i1:i2]) + "-]")
        if tag in ("replace", "insert"):
            parts.append("{+" + " ".join(b[j1:j2]) + "+}")
    return " ".join(p for p in parts if p.strip())


def word_diff_summary(changes: Iterable[dict], context_words: int = 6, max_chars: int = MAX_DIFF) -> str:
    """Compact word-level diff of every change: `[-removed-]` and `{+added+}` with a few words of
    unchanged context around each, hunks joined by an ellipsis."""
    hunks = [_hunk_summary(*_sides(c), context_words) for c in changes]
    return truncate_middle(ELLIPSIS.join(h for h in hunks if h), max_chars)


def _diff_words(changes: Iterable[dict], want: str) -> str:
    out: list[str] = []
    for c in changes:
        a, b = _sides(c)
        for tag, i1, i2, j1, j2 in _opcodes(a, b):
            if want == "added" and tag in ("replace", "insert"):
                out.extend(b[j1:j2])
            if want == "removed" and tag in ("replace", "delete"):
                out.extend(a[i1:i2])
    return " ".join(out)


def added_text(changes: Iterable[dict]) -> str:
    """The words the edit inserted (word-level diff), space-joined."""
    return _diff_words(changes, "added")


def removed_text(changes: Iterable[dict]) -> str:
    """The words the edit removed (word-level diff), space-joined."""
    return _diff_words(changes, "removed")


def _two_sided(changes: list[dict]) -> bool:
    return any((c.get("before") or "").strip() and (c.get("after") or "").strip() for c in changes)


def render_state(rec: dict) -> str:
    """The edit as one plain-text block: article, section, word diff, before, after, context."""
    changes = rec.get("changes") or [{"before": rec.get("before", ""), "after": rec.get("after", "")}]
    before = (rec.get("before") or "").strip()
    after = (rec.get("after") or "").strip()
    lines = [f"Article: {rec.get('title') or '(unknown)'}", f"Section: {rec.get('section') or '(lead section)'}", ""]
    if _two_sided(changes):
        lines += ["Word-level diff ([-removed-] {+added+}):", word_diff_summary(changes), ""]
    lines += ["Text before the edit:", truncate_middle(before, MAX_BEFORE) if before else "(nothing: the text was added)",
              "", "Text after the edit:", truncate_middle(after, MAX_AFTER) if after else "(nothing: the text was removed)"]
    context = (rec.get("context") or "").strip()
    if context:
        lines += ["", "Unchanged text around the edit:", truncate_middle(context, MAX_CONTEXT)]
    return "\n".join(lines)

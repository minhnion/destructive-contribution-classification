"""Wikitext -> plain text, and section-heading lookup."""

from __future__ import annotations

import re

import mwparserfromhell

_HEADING = re.compile(r"^\s*(=+)\s*(.+?)\s*\1\s*$")
_SPACES = re.compile(r"[ \t\u00a0]+")
# A line made only of table/template punctuation and/or bare HTML tags (e.g. "}}", "|}", "</gallery>").
_RESIDUE = re.compile(r"^(?:[{}|!\-\s]|</?[A-Za-z][^<>]*>)+$")
# Tags whose content is not visible article prose.
_INVISIBLE_TAGS = {"ref", "references", "gallery", "math", "score", "timeline", "templatedata"}
_FALLBACK_MARKUP = re.compile(r"\{\{.*?\}\}|<ref[^>]*?/>|<ref.*?</ref>|<!--.*?-->|<[^>]+>|'{2,}|\[\[(?:[^|\]]*\|)?|\]\]", re.S)


def _strip(wikitext: str) -> str:
    try:
        code = mwparserfromhell.parse(wikitext)
        for node in code.filter_tags(recursive=True):
            if str(node.tag).strip().lower() in _INVISIBLE_TAGS:
                try:
                    code.remove(node)
                except ValueError:  # already removed together with a parent
                    pass
        for node in code.filter_comments(recursive=True) + code.filter_templates(recursive=False):
            try:
                code.remove(node)
            except ValueError:
                pass
        return code.strip_code(normalize=True, collapse=True)
    except Exception:  # pragma: no cover - parser is lenient; keep a safe fallback
        return _FALLBACK_MARKUP.sub("", wikitext)


def to_plain(wikitext: str) -> str:
    """Visible text of a wikitext fragment; one output line per non-empty input line."""
    lines = []
    for line in _strip(wikitext).split("\n"):
        line = _SPACES.sub(" ", line).strip()
        if line and not _RESIDUE.match(line):
            lines.append(line)
    return "\n".join(lines)


def heading_before(lines: list[str], idx: int) -> str | None:
    """Plain-text title of the nearest heading at or above ``lines[idx]``."""
    for i in range(min(idx, len(lines) - 1), -1, -1):
        match = _HEADING.match(lines[i])
        if match:
            return to_plain(match.group(2)) or None
    return None

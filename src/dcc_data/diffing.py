"""Line-level diff between two versions of a document."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher


@dataclass(frozen=True)
class Hunk:
    """One contiguous change: ``old`` lines were replaced by ``new`` lines.

    ``old_start``/``new_start`` are the indices where the hunk begins in each version
    (for a pure insertion, ``old_start`` is the insertion point in the old version).
    """

    old: list[str]
    new: list[str]
    old_start: int
    new_start: int


def line_hunks(old_lines: list[str], new_lines: list[str]) -> list[Hunk]:
    # autojunk=False: Wikipedia articles repeat lines (blank lines, table rows); the
    # popularity heuristic would hide exactly the duplications vandals sometimes make.
    matcher = SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    return [
        Hunk(old=old_lines[i1:i2], new=new_lines[j1:j2], old_start=i1, new_start=j1)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    ]

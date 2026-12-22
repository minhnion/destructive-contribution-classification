"""Shortcut floors that need no model. Every learned method must beat these."""

from __future__ import annotations

from ..render import added_text, removed_text
from .base import Method


class AllPositive(Method):
    name, family = "all-positive", "baseline"

    def score(self, recs):
        return [{"score": 1.0, "raw": None, "error": None} for _ in recs]


class HasDeletion(Method):
    """HelloFresh shortcut: reverted edits almost always remove text."""
    name, family = "has-deletion", "baseline"

    def score(self, recs):
        return [{"score": 1.0 if (r.get("before") or "").strip() else 0.0, "raw": None, "error": None} for r in recs]


class DeletedShare(Method):
    """Removed words / (removed + added words): a continuous version of the shortcut."""
    name, family = "deleted-share", "baseline"

    def score(self, recs):
        out = []
        for r in recs:
            n_rem = len(removed_text(r["changes"]).split())
            n_add = len(added_text(r["changes"]).split())
            share = n_rem / (n_rem + n_add) if n_rem + n_add else 0.0
            out.append({"score": share, "raw": {"removed_words": n_rem, "added_words": n_add}, "error": None})
        return out

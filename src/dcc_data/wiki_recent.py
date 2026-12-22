"""Recent English Wikipedia edits -> shared schema, without the construction artefacts of HelloFresh.

Candidates come from the recent-changes feed (scripts/fetch_wiki_recent.py):
- reverted: undone on its own, exactly (same sha1 as the version before it), by another user;
- kept: neither reverted nor itself a revert, at least a week later.
Both groups go through the same text extraction as PAN, and are then sampled so that their edit forms (kind and
size) have the same distribution. The outcome is NOT the label: every sampled edit is labelled by reading it
(data/annotations/), because editors also revert good-faith edits. User names are never stored.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any, Iterable

from .diffing import line_hunks
from .pan import _context, _section
from .schema import build_record
from .wikitext import to_plain

SOURCE = "wiki-2026-12"
DAMAGE_TYPES = ("vandalism", "false_claim", "promotion", "removal")   # everything else is "none"
REVERT_TAGS = {"mw-undo", "mw-rollback", "mw-manual-revert"}
_NOT_KEPT = REVERT_TAGS | {"mw-reverted", "mw-new-redirect", "mw-removed-redirect", "mw-changed-redirect-target"}
_USER_LINK = re.compile(r"\[\[:?(?:en:)?(?:Special:Contrib[^\]]*|User[ _]talk:[^\]]*|User:[^\]]*)\]\]", re.I)
_BY_USER = re.compile(r"\b(by|version by|revision by) (?!\[user\])(?!\[\[)[^\s(:,;]+(?: [^\s(:,;]+){0,3}?(?=\s*(?:\(|:|,|;|\.|to (?:last|version|revision)|$))", re.I)
_REASONS = (
    ("vandalism", r"vandal|\brvv?v?\b(?=.*vand)|\brvv\b|cluebot|disrupt|nonsense|\bjoke|hoax|test edit|gibberish|not constructive|unconstructive"),
    ("removal", r"unexplained (?:content )?(?:removal|deletion|blanking)|content removal|removal of (?:sourced|content)|\bblank(?:ing|ed)"),
    ("promotion", r"promo|advert|\bspam|copyvio|copyright|\bnpov\b|\bpov\b|neutral|\bcoi\b"),
    ("unsourced", r"unsourc|unref|uncited|no source|\bsource|\bcit(?:e|ation|ing)|reliable|original research|verif"),
)

_BOILERPLATE = set("undid undo undoing revision revert reverted reverting edit edits by to the of last previous version good faith "
                   "user talk restored restore restoring rv en wp using ws tw hg huggle twinkle redwarn ultraviolet wikishield".split())


def clean_comment(comment: str) -> str:
    text = _USER_LINK.sub("[user]", comment or "")
    text = re.sub(r"~20\d\d-[\d-]+|\b\d{1,3}(?:\.\d{1,3}){3}\b|\b(?:[0-9A-F]{1,4}:){3,}[0-9A-F:]+", "[user]", text)
    return re.sub(r"\s+", " ", _BY_USER.sub(r"\1 [user]", text)).strip()


def revert_reason(comment: str) -> str:
    """Why the reverting editor says they undid the edit."""
    text = clean_comment(comment).lower()
    for name, pattern in _REASONS:
        if re.search(pattern, text):
            return name
    words = [w for w in re.findall(r"[a-z']+", text) if len(w) > 1 and w not in _BOILERPLATE]
    return "other" if len(words) >= 2 else "none given"


def pair_reverts(reverted: Iterable[dict], reverts: Iterable[dict]) -> list[dict[str, Any]]:
    """Edits whose very next revision undoes them, made by someone else. The caller still has to check that the
    revert restores the previous version exactly (revert.sha1 == sha1 of old_revid)."""
    undone_by = {r["old_revid"]: r for r in reverts}
    out = []
    for e in reverted:
        r = undone_by.get(e["revid"])
        if r is None or r.get("user") == e.get("user"):
            continue
        out.append({**{k: v for k, v in e.items() if k not in ("user", "comment")},
                    "revert": {"sha1": r.get("sha1"), "comment": clean_comment(r.get("comment", "")), "tags": r.get("tags", []),
                               "reason": revert_reason(r.get("comment", ""))}})
    return out


def is_anonymous(e: dict) -> bool | None:
    """True for IP and temporary accounts, None when the user name is hidden."""
    if e.get("anon") or e.get("temp"):
        return True
    return e["user"].startswith("~") if e.get("user") else None


def is_kept(e: dict) -> bool:
    return not e.get("bot") and not (set(e.get("tags", [])) & _NOT_KEPT)


def _count_refs(text: str) -> int:
    return len(re.findall(r"<ref[\s>/]", text, re.I))


def normalize_candidate(c: dict[str, Any], old_text: str, new_text: str) -> dict[str, Any] | None:
    """Plain-text (before, after) of one edit, in the shape build_record produces but still without label and split."""
    old, new = ([ln for ln in t.replace("\r\n", "\n").split("\n")] for t in (old_text, new_text))
    hunks = line_hunks(old, new)
    pairs = [(to_plain("\n".join(h.old)), to_plain("\n".join(h.new))) for h in hunks]
    changes = [{"before": b, "after": a} for b, a in pairs if b != a]
    if not changes:
        return None
    raw_old, raw_new = "\n".join("\n".join(h.old) for h in hunks), "\n".join("\n".join(h.new) for h in hunks)
    refs = _count_refs(raw_new) - _count_refs(raw_old)
    return {
        "id": f"{SOURCE}:{c['revid']}", "source": SOURCE, "title": c["title"], "section": _section(old, hunks[0]),
        "before": "\n".join(x["before"] for x in changes if x["before"]), "after": "\n".join(x["after"] for x in changes if x["after"]),
        "changes": changes, "context": _context(old, hunks[0], hunks[-1]), "timestamp": c["timestamp"], "outcome": c["outcome"],
        "meta": {"revid": c["revid"], "old_revid": c["old_revid"], "anonymous": c.get("anon"), "tags": c.get("tags", []),
                 "outcome": c["outcome"], "revert_reason": c.get("reason"), "revert_comment": c.get("revert_comment"),
                 "refs_added": max(0, refs), "refs_removed": max(0, -refs), "n_hunks": len(hunks)},
    }


def form_key(rec: dict[str, Any]) -> tuple:
    """Coarse form of an edit: which sides exist, how many regions, how much text on each side and net change."""
    step = lambda n: 0 if n == 0 else min(6, 1 + sum(n > t for t in (15, 50, 150, 400, 1200)))  # noqa: E731
    lb, la = len(rec["before"]), len(rec["after"])
    net = la - lb
    return (min(3, len(rec["changes"])), step(lb), step(la), (net > 0) - (net < 0), step(abs(net)))


def match_form(pool: list[dict[str, Any]], n_per_group: int, seed: int) -> list[dict[str, Any]]:
    """Equal-size reverted and kept groups with an identical distribution over form_key, shuffled together."""
    rng = random.Random(seed)
    cells: dict[tuple, dict[str, list]] = defaultdict(lambda: {"reverted": [], "kept": []})
    for r in sorted(pool, key=lambda r: str(r["id"])):
        cells[form_key(r)][r["outcome"]].append(r)
    pairs = []
    for key in sorted(cells):
        groups = cells[key]
        for g in groups.values():
            rng.shuffle(g)
        pairs += list(zip(groups["reverted"], groups["kept"]))
    rng.shuffle(pairs)
    out = [r for pair in pairs[:n_per_group] for r in pair]
    rng.shuffle(out)
    return out


def _word_diff(before: str, after: str, ctx: int) -> str:
    a, b = before.split(), after.split()
    parts = []
    ops = SequenceMatcher(None, a, b, autojunk=len(a) + len(b) > 4000).get_opcodes()
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag == "equal":
            w = a[i1:i2]
            head = w[:ctx] if k else []
            tail = w[-ctx:] if k < len(ops) - 1 else []
            parts.append(" ".join(w) if len(w) <= len(head) + len(tail) else " ".join(head + ["…"] + tail))
        else:
            parts += ["[-" + " ".join(a[i1:i2]) + "-]"] * (i2 > i1) + ["{+" + " ".join(b[j1:j2]) + "+}"] * (j2 > j1)
    return " ".join(parts)


def _cut(text: str, n: int) -> str:
    return text if len(text) <= n else f"{text[: n * 2 // 3]} […{len(text) - n} chars…] {text[-(n // 3):]}"


def label_view(number: int, rec: dict[str, Any], max_diff: int = 900, max_context: int = 160) -> str:
    """What the annotator sees. Deliberately silent about whether the edit was undone, why, and by whom."""
    m = rec["meta"]
    refs = "".join([f" refs+{m['refs_added']}" if m["refs_added"] else "", f" refs-{m['refs_removed']}" if m["refs_removed"] else ""])
    diff = " || ".join(_word_diff(c["before"], c["after"], 10) for c in rec["changes"])
    ctx = _cut(rec["context"].replace("\n", " "), max_context)
    return f"#{number} {rec['title']} § {rec['section'] or 'lead'}{refs}\n  {_cut(diff, max_diff)}" + (f"\n  ctx: {ctx}" if ctx else "")


def build_gold(pool: Iterable[dict[str, Any]], annotations: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Schema records for the labelled edits. label = 1 for every damage type; meta.damage_type keeps the type."""
    by_rev = {r["meta"]["revid"]: r for r in pool}
    out = []
    for a in annotations:
        if a["type"] not in (*DAMAGE_TYPES, "none"):
            raise ValueError(f"unknown damage type {a['type']!r}")
        r = by_rev.get(a["revid"])
        if r is None:
            raise ValueError(f"annotated edit {a['revid']} is not in the pool")
        out.append(build_record(
            source=SOURCE, edit_id=str(a["revid"]), title=r["title"], section=r["section"], changes=[(c["before"], c["after"]) for c in r["changes"]],
            context=r["context"], label=int(a["type"] != "none"), label_raw=a["type"], label_source="llm_annotator", label_confidence=a["confidence"],
            timestamp=r["timestamp"], split="test", meta={**r["meta"], "damage_type": a["type"]}))
    return out

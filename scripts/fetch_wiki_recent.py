"""Collect recent English Wikipedia edits for the wiki-2026-12 dataset. Read-only, no login; one request at a time.

  python -I scripts/fetch_wiki_recent.py list     # candidate edits per sampled day  -> data/raw/wiki-2026-12/candidates.jsonl
  python -I scripts/fetch_wiki_recent.py text     # old and new wikitext of each     -> data/raw/wiki-2026-12/pool.jsonl
  python -I scripts/fetch_wiki_recent.py rebuild  # only the labelled edits, from the committed annotation file

The recent-changes feed reaches back about 30 days, so after that only `rebuild` works. `text` writes normalized, unlabelled records and resumes where it stopped. User names are used in memory to tell
self-reverts apart and are not written to disk.
"""

from __future__ import annotations

import csv
import gzip
import http.client
import json
import os
import random
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dcc_data.wiki_recent import REVERT_TAGS, is_anonymous, is_kept, normalize_candidate, pair_reverts  # noqa: E402

RAW = Path(os.environ.get("WIKI_RAW") or ROOT / "data" / "raw" / "wiki-2026-12")
DAYS = ("2026-12-02", "2026-12-05", "2026-12-08", "2026-12-11")   # Wed, Sat, Tue, Fri; all at least 11 days old
KEPT_INSTANTS = 12                                                   # random times per day for the kept group
N_REVERTED, N_KEPT = 1600, 2600
PAUSE = 1.0


class Api:
    def __init__(self):
        self.conn = http.client.HTTPSConnection("en.wikipedia.org", timeout=60)
        self.n = 0

    def __call__(self, **q) -> dict:
        q.update(format="json", formatversion="2")
        headers = {"User-Agent": "edit-quality-research/0.1 (python http.client)", "Accept-Encoding": "gzip"}
        for attempt in range(8):
            time.sleep(PAUSE)
            try:
                self.conn.request("GET", "/w/api.php?" + urllib.parse.urlencode(q), headers=headers)
                r = self.conn.getresponse()
                body = r.read()
            except (http.client.HTTPException, OSError):
                self.conn.close()
                time.sleep(5 * (attempt + 1))
                continue
            if r.status == 200:
                self.n += 1
                return json.loads(gzip.decompress(body) if r.getheader("Content-Encoding") == "gzip" else body)
            time.sleep(max(5.0 * (attempt + 1), float(r.getheader("Retry-After") or 0)))
        raise RuntimeError("Wikipedia API kept failing")


def changes(api: Api, start: str, end: str | None, limit_total: int | None = None, **q) -> list[dict]:
    out, cont = [], {}
    while True:
        extra = {"rcend": end} if end else {}
        d = api(action="query", list="recentchanges", rcnamespace=0, rctype="edit", rcdir="newer", rcstart=start,
                rclimit="500" if limit_total is None else str(limit_total), rcprop="ids|title|timestamp|tags|flags|comment|user|sha1",
                **extra, **q, **cont)
        out += d["query"]["recentchanges"]
        cont = d.get("continue") or {}
        if not cont or (limit_total and len(out) >= limit_total):
            return out


def do_list(api: Api) -> None:
    rng = random.Random(20261222)
    rows: dict[int, dict] = {}
    for day in DAYS:
        reverted = changes(api, f"{day}T00:00:00Z", f"{day}T23:59:59Z", rctag="mw-reverted")
        next_day = f"{day[:8]}{int(day[8:]) + 1:02d}"
        reverts = [r for t in sorted(REVERT_TAGS) for r in changes(api, f"{day}T00:00:00Z", f"{next_day}T12:00:00Z", rctag=t)]
        pairs = pair_reverts([e for e in reverted if not set(e["tags"]) & (REVERT_TAGS | {"mw-changed-redirect-target", "mw-new-redirect"})], reverts)
        anon = {e["revid"]: is_anonymous(e) for e in reverted}
        for e in pairs:
            rows[e["revid"]] = {"revid": e["revid"], "old_revid": e["old_revid"], "title": e["title"], "timestamp": e["timestamp"], "anon": anon[e["revid"]],
                                "tags": e["tags"], "outcome": "reverted", "reason": e["revert"]["reason"], "revert_comment": e["revert"]["comment"],
                                "revert_tags": e["revert"]["tags"], "revert_sha1": e["revert"]["sha1"]}
        n_kept = 0
        for _ in range(KEPT_INSTANTS):
            at = f"{day}T{rng.randrange(24):02d}:{rng.randrange(60):02d}:00Z"
            for show in ("!bot", "anon|!bot"):
                for e in changes(api, at, None, limit_total=120, rcshow=show):
                    if is_kept(e) and e["revid"] not in rows:
                        n_kept += 1
                        rows[e["revid"]] = {"revid": e["revid"], "old_revid": e["old_revid"], "title": e["title"], "timestamp": e["timestamp"],
                                            "anon": is_anonymous(e), "tags": e["tags"], "outcome": "kept"}
        print(f"{day}: reverted {len(reverted)}, undone alone by someone else {len(pairs)}, kept candidates {n_kept}, requests so far {api.n}", flush=True)
    RAW.mkdir(parents=True, exist_ok=True)
    with open(RAW / "candidates.jsonl", "w", encoding="utf-8") as fh:
        for r in sorted(rows.values(), key=lambda r: r["revid"]):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def annotated() -> list[dict]:
    with open(ROOT / "data" / "annotations" / "wiki-2026-12.tsv", encoding="utf-8") as fh:
        return [{"revid": int(r["revid"]), "old_revid": int(r["old_revid"]), "timestamp": r["timestamp"], "outcome": r["outcome"], "tags": [],
                 "anon": r["anonymous"] == "1", "reason": r["revert_reason"] or None} for r in csv.DictReader(fh, delimiter="\t")]


def do_rebuild(api: Api) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    fetch_texts(api, annotated())


def do_text(api: Api) -> None:
    cands = [json.loads(line) for line in open(RAW / "candidates.jsonl", encoding="utf-8")]
    rng = random.Random(1)
    picked = []
    for outcome, n in (("reverted", N_REVERTED), ("kept", N_KEPT)):
        group = [c for c in cands if c["outcome"] == outcome]
        picked += rng.sample(group, min(n, len(group)))
    rng.shuffle(picked)
    fetch_texts(api, picked)


def fetch_texts(api: Api, picked: list[dict]) -> None:
    seen_path, pool_path = RAW / "seen.txt", RAW / "pool.jsonl"
    seen = set(map(int, seen_path.read_text().split())) if seen_path.exists() else set()
    todo = [c for c in picked if c["revid"] not in seen]
    t0, n_ok = time.time(), 0
    with open(pool_path, "a", encoding="utf-8") as out, open(seen_path, "a") as seen_fh:
        for i in range(0, len(todo), 20):
            batch, revs, cont = todo[i:i + 20], {}, {}
            while True:
                d = api(action="query", prop="revisions", revids="|".join(str(x) for c in batch for x in (c["revid"], c["old_revid"])),
                        rvprop="ids|sha1|content", rvslots="main", **cont)
                for p in d.get("query", {}).get("pages", []):
                    for r in p.get("revisions", []):
                        text = r.get("slots", {}).get("main", {}).get("content")
                        if text is not None:
                            revs[r["revid"]] = (r.get("sha1"), text, p["title"])
                cont = d.get("continue") or {}
                if not cont:
                    break
            for c in batch:
                old, new = revs.get(c["old_revid"]), revs.get(c["revid"])
                if old and new and c.get("revert_sha1") in (None, old[0]):
                    rec = normalize_candidate({"title": new[2], **c}, old[1], new[1])
                    if rec:
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_ok += 1
                seen_fh.write(f"{c['revid']}\n")
            out.flush(), seen_fh.flush()
            if (i // 20) % 10 == 0:
                print(f"{i + len(batch)}/{len(todo)} edits, {n_ok} usable, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n_ok} usable of {len(todo)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"list": do_list, "text": do_text, "rebuild": do_rebuild}[sys.argv[1]](Api())

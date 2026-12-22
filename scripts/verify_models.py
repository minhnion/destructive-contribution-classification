"""Verify downloaded checkpoints against the Hugging Face file listing at the pinned revision.

For every model in scripts/models.tsv: every file the download filters select must exist locally with
the published size, and every LFS file (weights) must match its published sha256.
Usage: python -I scripts/verify_models.py [--root DIR] [name ...]
Writes models/VERIFIED.tsv and exits 1 if anything is missing or mismatched.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK = 16 << 20


def parse_filters(text: str) -> tuple[list[str], list[str]]:
    toks = text.split()
    inc = [toks[i + 1] for i, t in enumerate(toks) if t == "--include"]
    exc = [toks[i + 1] for i, t in enumerate(toks) if t == "--exclude"]
    return inc, exc


def selected(path: str, inc: list[str], exc: list[str]) -> bool:
    if inc and not any(fnmatch.fnmatch(path, p) for p in inc):
        return False
    return not any(fnmatch.fnmatch(path, p) for p in exc)


def remote_files(repo: str, rev: str) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        return [t for t in json.load(r) if t["type"] == "file"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def check_model(root: Path, name: str, repo: str, rev: str, filters: str, pool: ThreadPoolExecutor) -> dict:
    inc, exc = parse_filters(filters)
    expected = [f for f in remote_files(repo, rev) if selected(f["path"], inc, exc)]
    base = root / "models" / name
    problems, to_hash = [], []
    for f in expected:
        p = base / f["path"]
        if not p.is_file():
            problems.append(f"missing {f['path']}")
        elif p.stat().st_size != f["size"]:
            problems.append(f"size {f['path']}: {p.stat().st_size} != {f['size']}")
        elif f.get("lfs"):
            to_hash.append((p, f))
    hashes = pool.map(lambda pf: (pf[1], sha256(pf[0])), to_hash)
    for f, digest in hashes:
        if digest != f["lfs"]["oid"]:
            problems.append(f"sha256 {f['path']}")
    return {
        "name": name, "repo": repo, "revision": rev, "n_files": len(expected), "n_hashed": len(to_hash),
        "bytes": sum(f["size"] for f in expected), "problems": problems,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("names", nargs="*")
    args = ap.parse_args(argv)
    rows = []
    for line in (args.root / "scripts" / "models.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t") + [""] * 6
        if not args.names or cols[0] in args.names:
            rows.append(cols[:6])
    results, ok = [], True
    with ThreadPoolExecutor(8) as pool:
        for name, repo, rev, role, license_, filters in rows:
            t = time.time()
            r = check_model(args.root, name, repo, rev, filters, pool)
            r.update(role=role, license=license_)
            results.append(r)
            ok &= not r["problems"]
            status = "OK" if not r["problems"] else "FAIL " + "; ".join(r["problems"][:5])
            print(f"{name:28s} {r['n_files']:3d} files {r['bytes'] / 1e9:7.2f} GB  sha256 {r['n_hashed']:2d}  "
                  f"{time.time() - t:5.0f}s  {status}", flush=True)
    out = args.root / "models" / "VERIFIED.tsv"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("name\trepo\trevision\trole\tlicense\tn_files\tbytes\tstatus\n")
        for r in results:
            status = "ok" if not r["problems"] else "FAIL: " + "; ".join(r["problems"])
            fh.write(f"{r['name']}\t{r['repo']}\t{r['revision']}\t{r['role']}\t{r['license']}\t{r['n_files']}\t{r['bytes']}\t{status}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

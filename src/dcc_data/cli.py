"""Command line entry point: python -I -m dcc_data {pan,pan11,hellofresh,validate} ..."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .hellofresh import normalize_hellofresh
from .pan import normalize_pan, normalize_pan11
from .validate import validate_output_dir


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dcc_data", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pan", help="normalize PAN-WVC-10")
    p.add_argument("--raw", type=Path, required=True, help="dir containing edits.csv, gold-annotations.csv, article-revisions/")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--progress-every", type=int, default=2000)

    p11 = sub.add_parser("pan11", help="normalize the English part of PAN-WVC-11 (held-out test set)")
    p11.add_argument("--raw", type=Path, required=True, help="dir containing edits-en.csv, article-revisions-en/")
    p11.add_argument("--out", type=Path, required=True)
    p11.add_argument("--exclude", type=Path, help="normalized PAN-WVC-10 all.jsonl; edits it already holds are dropped")
    p11.add_argument("--workers", type=int, default=1)

    h = sub.add_parser("hellofresh", help="normalize HelloFresh Wikipedia edits")
    h.add_argument("--raw", type=Path, required=True, help="dir containing wiki_all_{kept,reverted}_*_24.csv")
    h.add_argument("--out", type=Path, required=True)

    v = sub.add_parser("validate", help="check invariants of a normalized output dir")
    v.add_argument("out_dir", type=Path)
    v.add_argument("--group-field", required=True, help="field (dotted path allowed, e.g. meta.article_id) that must not cross splits")
    v.add_argument("--disjoint-splits", default="train,dev,test", help="comma-separated splits that must not share a group")

    args = parser.parse_args(argv)
    started = time.time()
    if args.cmd == "pan":
        stats = normalize_pan(args.raw, args.out, workers=args.workers, progress_every=args.progress_every)
    elif args.cmd == "pan11":
        seen = set()
        if args.exclude:
            with open(args.exclude, encoding="utf-8") as fh:
                seen = {json.loads(line)["meta"]["new_revid"] for line in fh}
        stats = normalize_pan11(args.raw, args.out, workers=args.workers, exclude_new_revids=seen)
    elif args.cmd == "hellofresh":
        stats = normalize_hellofresh(args.raw, args.out)
    else:
        report = validate_output_dir(args.out_dir, args.group_field, tuple(args.disjoint_splits.split(",")))
        _print(report)
        return 0 if report["ok"] else 1
    stats["elapsed_s"] = round(time.time() - started, 1)
    _print(stats)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

"""python -m dcc_bench {list,score,report}"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import DATASETS, RESULTS, SPLITS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dcc_bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ls = sub.add_parser("list", help="method names, optionally only those needing one served model")
    ls.add_argument("--server", help="served model name; 'none' = methods that need no server")

    sc = sub.add_parser("score", help="score dev and test with one or more methods (resumes)")
    sc.add_argument("methods", nargs="+")
    sc.add_argument("--datasets", default=",".join(DATASETS))
    sc.add_argument("--splits", default=",".join(SPLITS))
    sc.add_argument("--limit", type=int, help="only this many records per split (fixed subset)")
    sc.add_argument("--fresh", action="store_true", help="discard existing scores of these methods")
    sc.add_argument("--results", type=Path, default=RESULTS)
    sc.add_argument("--url", default="http://127.0.0.1:8100")
    sc.add_argument("--shim-url", default="http://127.0.0.1:8101")

    pd = sub.add_parser("pending", help="how many records these methods still have to score")
    pd.add_argument("methods", nargs="+")
    pd.add_argument("--datasets", default=",".join(DATASETS))
    pd.add_argument("--splits", default=",".join(SPLITS))
    pd.add_argument("--limit", type=int)
    pd.add_argument("--results", type=Path, default=RESULTS)

    rp = sub.add_parser("report", help="metrics from the score files")
    rp.add_argument("--results", type=Path, default=RESULTS)
    rp.add_argument("--datasets", help="default: every dataset with test scores")
    rp.add_argument("--n-boot", type=int, default=1000)
    rp.add_argument("--limit", type=int, help="evaluate on the same fixed subset a --limit run scored")

    args = ap.parse_args(argv)
    if args.cmd == "list":
        from .methods import METHODS
        for name, cls in METHODS.items():
            if args.server is None or (cls.server or "none") == args.server:
                print(name)
        return 0
    if args.cmd == "score":
        from .methods import Ctx, get
        from .runner import run
        import traceback
        status = 0
        for name in args.methods:  # one failing method must not stop the others; the exit code reports it
            m = get(name)
            try:
                out = run(m, args.datasets.split(","), args.splits.split(","), results_dir=args.results,
                          limit=args.limit, fresh=args.fresh, ctx=Ctx(url=args.url, shim_url=args.shim_url))
            except Exception:
                traceback.print_exc()
                print(f"FAILED method {name}", file=sys.stderr, flush=True)
                status = 1
                continue
            print(json.dumps({"method": name, "summary": out}), flush=True)
        return status
    if args.cmd == "pending":
        from .data import load_split, subsample
        from .store import read_scores
        n = 0
        for name in args.methods:
            for ds in args.datasets.split(","):
                for sp in args.splits.split(","):
                    rows = read_scores(args.results / "scores" / name / f"{ds}.{sp}.jsonl")
                    done = {i for i, r in rows.items() if not r.get("error")}
                    n += sum(r["id"] not in done for r in subsample(load_split(ds, sp), args.limit))
        print(n)
        return 0
    if args.cmd == "report":
        from .report import build_report, to_markdown, write_report, scored_datasets
        rep = build_report(args.results, datasets=args.datasets.split(",") if args.datasets else scored_datasets(args.results), n_boot=args.n_boot, limit=args.limit)
        j, m = write_report(rep, args.results)
        print(to_markdown(rep))
        print(f"wrote {j} and {m}", file=sys.stderr)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

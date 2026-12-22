"""Extra analysis for the benchmark report: score resolution, hard labels of the reasoning runs, agreement
between methods, and where the best method fails. Reads results/scores, writes results/analysis.json.

  python -I scripts/analyze_bench.py [--results results]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dcc_bench.data import DATASETS, load_split  # noqa: E402
from dcc_bench.metrics import average_precision, metrics_at_threshold  # noqa: E402
from dcc_bench.store import read_scores  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    summary = json.loads((args.results / "summary.json").read_text())
    out: dict = {}
    for ds in DATASETS:
        test = load_split(ds, "test")
        y = np.array([r["label"] for r in test])
        methods = {m: r for m, r in summary.get(ds, {}).items() if r.get("status") == "ok"}
        scores, info = {}, {}
        for m in methods:
            rows = read_scores(args.results / "scores" / m / f"{ds}.test.jsonl")
            s = np.array([rows[r["id"]]["score"] for r in test], dtype=float)
            s[np.isnan(s)] = 0.5
            scores[m] = s
            d = {"share_extreme": round(float(np.mean((s < 0.01) | (s > 0.99))), 3),
                 "distinct_values": int(len(np.unique(np.round(s, 4))))}
            hard = [rows[r["id"]].get("raw", {}) or {} for r in test]
            if any("hard" in h for h in hard):
                hl = np.array([h.get("hard") if h.get("hard") is not None else 0 for h in hard], dtype=float)
                mt = metrics_at_threshold(y, hl, 0.5)
                d["hard_label"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in mt.items()}
                d["truncated"] = int(sum(h.get("finish") == "length" for h in hard))
            if any("closed" in h for h in hard):
                d["thought_closed"] = round(float(np.mean([bool(h.get("closed")) for h in hard])), 3)
                d["thought_tokens_mean"] = round(float(np.mean([h.get("thought_tokens") or 0 for h in hard])), 1)
            info[m] = d
        ranked = sorted(methods, key=lambda m: -(methods[m]["test"]["ap"] or 0))
        # chosen by dev AP, so that the combination below does not peek at test labels
        top = sorted((m for m in methods if methods[m]["family"] != "baseline"), key=lambda m: -(methods[m]["dev"]["ap"] or 0))[:6]
        corr = {a: {b: round(float(np.corrcoef(np.argsort(np.argsort(scores[a])), np.argsort(np.argsort(scores[b])))[0, 1]), 3)
                    for b in top} for a in top}
        # mean of ranks of the top-3 non-baseline methods: a free, untrained combination
        k3 = top[:3]
        ranks = np.mean([np.argsort(np.argsort(scores[m])) / (len(y) - 1) for m in k3], axis=0)
        out[ds] = {"per_method": info, "rank_correlation_top6": corr,
                   "rank_average_top3": {"methods": k3, "ap": round(average_precision(y, ranks), 4)}}
        best = ranked[0]
        thr = methods[best]["threshold"]
        recs = sorted(zip(test, scores[best]), key=lambda t: -t[1])
        fp = [{"id": r["id"], "score": round(float(s), 3), "title": r["title"], "before": r["before"][:200],
               "after": r["after"][:200]} for r, s in recs if r["label"] == 0 and s >= thr][:8]
        fn = [{"id": r["id"], "score": round(float(s), 3), "title": r["title"], "before": r["before"][:200],
               "after": r["after"][:200]} for r, s in reversed(recs) if r["label"] == 1][:8]
        out[ds]["best"] = {"method": best, "top_false_positives": fp, "worst_false_negatives": fn}
    (args.results / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({ds: {k: v for k, v in o.items() if k != "best"} for ds, o in out.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

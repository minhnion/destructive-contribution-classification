"""Fit score combinations on PAN-WVC-10 dev and test them, unchanged, on every evaluation set.

  python -I scripts/combine_scores.py [DATASET...]      # default: all sets with scores; writes results/combinations.json

The list of combinations was fixed before any score on pan-wvc-11-en or wiki-2026-12 was looked at.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dcc_bench.combine import combo_features, evaluate_combo  # noqa: E402
from dcc_bench.data import load_split  # noqa: E402
from dcc_bench.metrics import best_f1_threshold, metrics_at_threshold  # noqa: E402
from dcc_bench.store import read_scores  # noqa: E402

DEV = "pan-wvc-10"
AJ, JUDGE, T27, T9, SG = "anyjev-l0-qwen3.8-27b", "qwen3.8-27b-judge", "t-decision-1-27b", "t-decision-1-9b", "gpt-oss-safeguard-20b-direct"
QS, TS = "qwen3.8-27b-split", "t-decision-1-9b-split"
COMBOS = {  # name -> (methods, use the form of the edit)
    "AnyJev + form": ([AJ], True),
    "AnyJev + judge": ([AJ, JUDGE], False),
    "AnyJev + judge + form": ([AJ, JUDGE], True),
    "T-Decision-9B split questions": ([TS], False),
    "T-Decision-9B whole + split": ([T9, TS], False),
    "T-Decision-9B whole + split + form": ([T9, TS], True),
    "Qwen split questions": ([QS], False),
    "AnyJev + Qwen split": ([AJ, QS], False),
    "AnyJev + judge + Qwen split": ([AJ, JUDGE, QS], False),
    "AnyJev + judge + Qwen split + form": ([AJ, JUDGE, QS], True),
    "small models: T-Decision-9B + safeguard-20b": ([T9, SG], False),
    "small models + 9B split": ([T9, SG, TS], False),
    "small models + 9B split + form": ([T9, SG, TS], True),
    "five models": ([AJ, JUDGE, T27, T9, SG], False),
    "five models + form": ([AJ, JUDGE, T27, T9, SG], True),
    "five models + both splits": ([AJ, JUDGE, T27, T9, SG, QS, TS], False),
    "five models + both splits + form": ([AJ, JUDGE, T27, T9, SG, QS, TS], True),
}
RES = ROOT / "results"


def rows_for(ds: str, split: str, methods) -> dict:
    return {m: read_scores(p) if (p := RES / "scores" / m / f"{ds}.{split}.jsonl").exists() else {} for m in methods}


def one(job):
    ds, name = job
    methods, form = COMBOS[name]
    dev, test = load_split(DEV, "dev"), load_split(ds, "test")
    rd, rt = rows_for(DEV, "dev", [*methods, AJ]), rows_for(ds, "test", [*methods, AJ])
    if any(r["id"] not in rd[m] for m in methods for r in dev) or any(r["id"] not in rt[m] for m in methods for r in test):
        return ds, name, None
    y = np.array([r["label"] for r in test])
    has_base = all(r["id"] in rt[AJ] for r in test)
    base = np.nan_to_num(np.array([rt[AJ][r["id"]]["score"] for r in test], dtype=float), nan=0.5) if has_base else None
    out = evaluate_combo(combo_features(dev, rd, methods, form), np.array([r["label"] for r in dev]),
                         combo_features(test, rt, methods, form), y, baseline=base)
    out.pop("scores")
    return ds, name, {k: [round(x, 4) for x in v] if isinstance(v, list) else round(v, 4) for k, v in out.items()}


def singles(ds: str) -> dict:
    out = {}
    dev, test = load_split(DEV, "dev"), load_split(ds, "test")
    yd, yt = (np.array([r["label"] for r in q]) for q in (dev, test))
    for m in (AJ, JUDGE, T27, T9, SG, QS, TS, "openjev-fp8"):
        rd, rt = rows_for(DEV, "dev", [m])[m], rows_for(ds, "test", [m])[m]
        if all(r["id"] in rd for r in dev) and all(r["id"] in rt for r in test):
            sd, st = (np.nan_to_num(np.array([q[r["id"]]["score"] for r in recs], dtype=float), nan=0.5) for q, recs in ((rd, dev), (rt, test)))
            from dcc_bench.metrics import average_precision, roc_auc
            at = metrics_at_threshold(yt, st, best_f1_threshold(yd, sd)[0])
            out[m] = {"ap": round(average_precision(yt, st), 4), "auc": round(roc_auc(yt, st), 4), **{k: round(at[k], 4) for k in ("f1", "precision", "recall")}}
    return out


def main() -> int:
    sets = sys.argv[1:] or [d for d in ("pan-wvc-10", "pan-wvc-11-en", "wiki-2026-12") if (ROOT / "data/processed" / d / "test.jsonl").exists()]
    out = {ds: {"single": singles(ds), "combined": {}} for ds in sets}
    with ProcessPoolExecutor(8) as ex:
        for ds, name, res in ex.map(one, [(ds, n) for ds in sets for n in COMBOS]):
            if res:
                out[ds]["combined"][name] = res
    (RES / "combinations.json").write_text(json.dumps(out, indent=1))
    for ds, r in out.items():
        print(f"\n## {ds}")
        for kind in ("single", "combined"):
            for n, v in sorted(r[kind].items(), key=lambda kv: -kv[1]["ap"]):
                gain = f"  gain over AnyJev {v['ap'] - v['baseline_ap']:+.3f} [{v['ap_gain_ci'][0]:+.3f}, {v['ap_gain_ci'][1]:+.3f}]" if "ap_gain_ci" in v else ""
                print(f"  {kind:8s} {n:46s} AP {v['ap']:.3f} AUC {v['auc']:.3f} F1 {v['f1']:.3f} (P {v['precision']:.3f} R {v['recall']:.3f}){gain}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

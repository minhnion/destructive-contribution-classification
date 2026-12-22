"""Is a dataset's label readable from the form of the edit alone? Writes results/shape_leak.json.

For each dataset: train the form-only model on its train split (or on --train-on), test it on the test split, and
report every scored method's ROC-AUC on pairs of edits of similar form.

  python -I scripts/check_shape_leak.py pan-wvc-10 hellofresh-wiki
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from dcc_bench.data import load_split  # noqa: E402
from dcc_bench.metrics import average_precision, roc_auc  # noqa: E402
from dcc_bench.shape import matched_auc, shape_features  # noqa: E402
from dcc_bench.store import read_scores  # noqa: E402


def matrix(recs):
    with ProcessPoolExecutor(8) as ex:
        return np.array(list(ex.map(shape_features, recs, chunksize=64)), dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--train-on", default="train", help="split the form-only model is trained on")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    path = args.results / "shape_leak.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for ds in args.datasets:
        tr, te = load_split(ds, args.train_on), load_split(ds, "test")
        ytr, y = (np.array([r["label"] for r in q]) for q in (tr, te))
        model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.07, random_state=0).fit(matrix(tr), ytr)
        shape = model.predict_proba(matrix(te))[:, 1]
        res = {"train_split": args.train_on, "n_train": len(tr), "n_test": len(te), "prevalence": round(float(y.mean()), 4),
               "form_only": {"ap": round(average_precision(y, shape), 4), "auc": round(roc_auc(y, shape), 4)}, "methods": {}}
        for d in sorted((args.results / "scores").iterdir()):
            rows = read_scores(d / f"{ds}.test.jsonl") if (d / f"{ds}.test.jsonl").exists() else {}
            if any(r["id"] not in rows for r in te):
                continue
            s = np.array([rows[r["id"]]["score"] for r in te], dtype=float)
            s[np.isnan(s)] = 0.5
            res["methods"][d.name] = {"auc": round(roc_auc(y, s), 4), "auc_same_form": round(matched_auc(y, s, shape), 4)}
        out[ds] = res
        print(ds, json.dumps(res["form_only"]), "prevalence", res["prevalence"])
        for m, v in sorted(res["methods"].items(), key=lambda kv: -kv[1]["auc_same_form"]):
            print(f"   {m:32s} auc {v['auc']:.3f}  same form {v['auc_same_form']:.3f}")
    path.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

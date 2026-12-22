"""Combine the scores of several methods (and the form of the edit) with a small logistic regression.

Everything is fitted on a dev split; test sets are only scored. The features are log-odds, so a method that is
confident but badly calibrated is rescaled rather than trusted as is.
"""

from __future__ import annotations

import numpy as np

from .metrics import average_precision, best_f1_threshold, metrics_at_threshold, roc_auc
from .shape import shape_matrix


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def combo_features(recs: list[dict], rows: dict[str, dict], methods: list[str], form: bool) -> np.ndarray:
    """One column per method; a split-question method (raw.q) gives one column per question; `form` adds dcc_bench.shape."""
    cols = []
    for m in methods:
        got = [rows[m][r["id"]] for r in recs]
        q = (got[0].get("raw") or {}).get("q") if isinstance(got[0].get("raw"), dict) else None
        if q:
            cols += [logit([g["raw"]["q"][k] for g in got]) for k in sorted(q)]
        else:
            s = np.array([g["score"] for g in got], dtype=float)
            s[np.isnan(s)] = 0.5
            cols.append(logit(s))
    x = np.stack(cols, 1) if cols else np.zeros((len(recs), 0))
    return np.hstack([x, shape_matrix(recs)]) if form else x


def new_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=2000))


def evaluate_combo(x_dev, y_dev, x_test, y_test, baseline: np.ndarray | None = None, n_boot: int = 1000) -> dict:
    """Fit on dev, take the F1 threshold from out-of-fold dev predictions, score test. `baseline` = test scores of the
    method to beat; the gain in AP comes with a paired bootstrap interval."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    oof = cross_val_predict(new_model(), x_dev, y_dev, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    t, _ = best_f1_threshold(y_dev, oof)
    p = new_model().fit(x_dev, y_dev).predict_proba(x_test)[:, 1]
    at = metrics_at_threshold(y_test, p, t)
    out = {"ap": average_precision(y_test, p), "auc": roc_auc(y_test, p), "f1": at["f1"], "precision": at["precision"], "recall": at["recall"],
           "threshold": float(t), "scores": p}
    if baseline is not None:
        rng, gains = np.random.default_rng(0), []
        for _ in range(n_boot):
            i = rng.integers(0, len(y_test), len(y_test))
            if y_test[i].any():
                gains.append(average_precision(y_test[i], p[i]) - average_precision(y_test[i], baseline[i]))
        out["baseline_ap"] = average_precision(y_test, baseline)
        out["ap_gain_ci"] = [float(v) for v in np.percentile(gains, [2.5, 97.5])]
    return out

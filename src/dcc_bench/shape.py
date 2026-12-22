"""How much of a dataset's label can be read off the *form* of an edit, without reading a word.

A dataset whose construction treated the two classes differently leaks its label through edit size, number of
changed regions or punctuation. `shape_leak` trains a small model on such features only; `matched_auc` scores a
method on pairs of edits of similar form, so that what is left is what the method gets from the content.
"""

from __future__ import annotations

import re

import numpy as np

from .metrics import average_precision, roc_auc
from .render import added_text, removed_text

_WORD = re.compile(r"\w+")
_CAP = 3000
FEATURES = ("add_only", "delete_only", "replace", "log_words_added", "log_words_removed", "log_chars_before",
            "log_chars_after", "chars_after_minus_before", "n_changes", "n_changes_without_before",
            "n_changes_without_after", "upper_added", "digit_added", "punct_added", "upper_removed",
            "digit_removed", "punct_removed")


def _char_shares(text: str) -> list[float]:
    n = max(1, len(text))
    return [sum(c.isupper() for c in text) / n, sum(c.isdigit() for c in text) / n,
            sum(not c.isalnum() and not c.isspace() for c in text) / n]


def shape_features(rec: dict) -> list[float]:
    added, removed = added_text(rec["changes"])[:_CAP], removed_text(rec["changes"])[:_CAP]
    na, nd = len(_WORD.findall(added)), len(_WORD.findall(removed))
    lb, la = len(rec["before"]), len(rec["after"])
    return [float(na > 0 and nd == 0), float(nd > 0 and na == 0), float(na > 0 and nd > 0),
            np.log1p(na), np.log1p(nd), np.log1p(lb), np.log1p(la), float(la - lb), float(len(rec["changes"])),
            float(sum(not c["before"] for c in rec["changes"])), float(sum(not c["after"] for c in rec["changes"])),
            *_char_shares(added), *_char_shares(removed)]


def shape_matrix(recs: list[dict]) -> np.ndarray:
    return np.array([shape_features(r) for r in recs], dtype=np.float64)


def fit_shape_model(recs: list[dict]):
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.07, random_state=0)
    return model.fit(shape_matrix(recs), np.array([r["label"] for r in recs]))


def shape_leak(train: list[dict], test: list[dict]) -> dict:
    """Test AP and ROC-AUC of a model that sees only the form of the edit, and its scores."""
    p = fit_shape_model(train).predict_proba(shape_matrix(test))[:, 1]
    y = np.array([r["label"] for r in test])
    return {"ap": average_precision(y, p), "auc": roc_auc(y, p), "prevalence": float(y.mean()), "scores": p}


def matched_auc(y, score, shape_score, bins: int = 20) -> float:
    """ROC-AUC over (destructive, not destructive) pairs that fall in the same quantile bin of shape_score.
    0.5 = the method knows nothing beyond the form of the edit."""
    y, score, shape_score = np.asarray(y), np.asarray(score, float), np.asarray(shape_score, float)
    bin_of = np.digitize(shape_score, np.unique(np.quantile(shape_score, np.linspace(0, 1, bins + 1)[1:-1])))
    total = pairs = 0.0
    for b in np.unique(bin_of):
        m = bin_of == b
        n = float(y[m].sum()) * float((y[m] == 0).sum())
        if n:
            total += roc_auc(y[m], score[m]) * n
            pairs += n
    if not pairs:
        raise ValueError("no bin holds both classes")
    return total / pairs

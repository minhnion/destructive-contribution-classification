"""Binary classification metrics in plain numpy (sklearn conventions, cross-checked in tests).

Positive class = destructive (label 1). Scores are P(destructive) or any monotone score.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def _arrays(y: Sequence, s: Sequence) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError("labels and scores differ in length")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN; impute before computing metrics")
    return y, s


def _curve(y: np.ndarray, s: np.ndarray):
    """tps, fps and threshold at every distinct score, highest score first."""
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    last = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[last]
    fps = (last + 1) - tps
    return tps, fps, s_sorted[last]


def average_precision(y: Sequence, s: Sequence) -> float:
    y, s = _arrays(y, s)
    n_pos = int(y.sum())
    if n_pos == 0:
        return math.nan
    tps, fps, _ = _curve(y, s)
    precision = tps / (tps + fps)
    recall = tps / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _average_ranks(s: np.ndarray) -> np.ndarray:
    """1-based ranks, ties sharing the mean of their ranks."""
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ends = np.cumsum(cnt)
    return ((ends - cnt + 1 + ends) / 2.0)[inv]


def roc_auc(y: Sequence, s: Sequence) -> float:
    y, s = _arrays(y, s)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = _average_ranks(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier(y: Sequence, s: Sequence) -> float:
    y, s = _arrays(y, s)
    return float(np.mean((s - y) ** 2))


def ece(y: Sequence, s: Sequence, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins over [0, 1]."""
    y, s = _arrays(y, s)
    idx = np.minimum((s.clip(0.0, 1.0) * bins).astype(np.int64), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - s[mask].mean())
    return float(total)


def metrics_at_threshold(y: Sequence, s: Sequence, threshold: float) -> dict:
    """Predict destructive when score >= threshold."""
    y, s = _arrays(y, s)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "accuracy": (tp + tn) / len(y) if len(y) else math.nan,
            "pred_pos_rate": float(pred.mean()) if len(y) else math.nan}


def best_f1_threshold(y: Sequence, s: Sequence) -> tuple[float, float]:
    """The score value that maximises F1 of the positive class when used as `score >= t`.
    Ties go to the highest such threshold (fewest predicted positives)."""
    y, s = _arrays(y, s)
    tps, fps, thresholds = _curve(y, s)
    n_pos = int(y.sum())
    f1 = np.where(tps > 0, 2 * tps / (tps + fps + n_pos), 0.0)
    k = int(np.argmax(f1))
    return float(thresholds[k]), float(f1[k])


def bootstrap_ci(y: Sequence, s: Sequence, fn: Callable[[np.ndarray, np.ndarray], float], n: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval of fn(y, s) over resampled examples."""
    y, s = _arrays(y, s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        v = fn(y[idx], s[idx])
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return math.nan, math.nan
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)

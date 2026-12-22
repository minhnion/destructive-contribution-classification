import math

import numpy as np
import pytest

from dcc_bench.metrics import (
    average_precision,
    best_f1_threshold,
    bootstrap_ci,
    brier,
    ece,
    metrics_at_threshold,
    roc_auc,
)


def test_average_precision_hand_example():
    # ranks: 0.9(1) 0.8(0) 0.7(1) 0.1(0) -> precision at hits: 1/1, 2/3 -> AP = (1 + 2/3) / 2
    y = [1, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.1]
    assert average_precision(y, s) == pytest.approx((1 + 2 / 3) / 2)


def test_average_precision_perfect_and_ties():
    assert average_precision([0, 1, 1], [0.1, 0.5, 0.9]) == pytest.approx(1.0)
    # all tied: one threshold, precision = prevalence
    assert average_precision([0, 1, 0, 1], [0.5] * 4) == pytest.approx(0.5)


def test_roc_auc_hand_example_with_ties():
    y = [1, 0, 1, 0]
    s = [0.9, 0.9, 0.7, 0.1]
    # pairs (pos, neg): (0.9,0.9)=0.5 (0.9,0.1)=1 (0.7,0.9)=0 (0.7,0.1)=1 -> 2.5/4
    assert roc_auc(y, s) == pytest.approx(0.625)


def test_degenerate_single_class_is_nan():
    assert math.isnan(roc_auc([1, 1], [0.2, 0.3]))
    assert math.isnan(average_precision([0, 0], [0.2, 0.3]))


def test_matches_sklearn_on_random_data():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500) + 0.3 * y, 2)  # rounding creates ties
    assert average_precision(y, s) == pytest.approx(sk.average_precision_score(y, s))
    assert roc_auc(y, s) == pytest.approx(sk.roc_auc_score(y, s))
    assert brier(y, s.clip(0, 1)) == pytest.approx(sk.brier_score_loss(y, s.clip(0, 1)))


def test_metrics_at_threshold_counts():
    m = metrics_at_threshold([1, 0, 1, 0, 1], [0.9, 0.6, 0.4, 0.2, 0.8], 0.5)
    # predicted positive: 0.9, 0.6, 0.8 -> tp=2 fp=1 fn=1
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)


def test_best_f1_threshold_is_a_score_value_and_maximises_f1():
    y = [1, 0, 1, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    t, f1 = best_f1_threshold(y, s)
    assert t in s
    best = max(metrics_at_threshold(y, s, c)["f1"] for c in s)
    assert f1 == pytest.approx(best)
    assert metrics_at_threshold(y, s, t)["f1"] == pytest.approx(f1)


def test_best_f1_threshold_handles_constant_scores():
    t, f1 = best_f1_threshold([1, 0, 0], [0.5, 0.5, 0.5])
    assert t == 0.5 and f1 == pytest.approx(0.5)


def test_ece_perfectly_calibrated_bins():
    # in bin [0.2,0.3) predictions 0.25 with 1 of 4 positive -> calibrated
    y = [1, 0, 0, 0]
    s = [0.25] * 4
    assert ece(y, s) == pytest.approx(0.0)
    assert ece([1, 1], [0.0, 0.0]) == pytest.approx(1.0)


def test_bootstrap_ci_is_deterministic_and_brackets_point():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = rng.random(300) + 0.5 * y
    lo, hi = bootstrap_ci(y, s, average_precision, n=200, seed=7)
    lo2, hi2 = bootstrap_ci(y, s, average_precision, n=200, seed=7)
    assert (lo, hi) == (lo2, hi2)
    assert lo <= average_precision(y, s) <= hi

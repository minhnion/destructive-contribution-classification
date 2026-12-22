import numpy as np
import pytest

from dcc_bench.metrics import roc_auc
from dcc_bench.shape import FEATURES, matched_auc, shape_matrix, shape_leak


def rec(i, before, after, label=0):
    pairs = [{"before": before, "after": after}]
    return {"id": f"x:{i}", "title": "T", "before": before, "after": after, "changes": pairs, "label": label}


def test_features_describe_form_not_words():
    a = shape_matrix([rec(1, "", "the cat sat")])
    b = shape_matrix([rec(2, "", "the dog ran")])  # other words, same form
    assert a.shape == (1, len(FEATURES))
    assert np.array_equal(a, b)


def test_features_separate_add_delete_replace():
    m = shape_matrix([rec(1, "", "new words here"), rec(2, "old words here", ""), rec(3, "old words", "new words")])
    idx = [FEATURES.index(n) for n in ("add_only", "delete_only", "replace")]
    assert m[:, idx].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_matched_auc_ignores_signal_that_comes_only_from_shape():
    rng = np.random.default_rng(0)
    shape = rng.random(4000)
    y = (rng.random(4000) < shape).astype(int)          # label driven by shape alone
    assert roc_auc(y, shape) > 0.8
    assert abs(matched_auc(y, shape + rng.normal(0, 1e-3, 4000), shape, bins=20) - 0.5) < 0.1


def test_matched_auc_keeps_signal_independent_of_shape():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    assert matched_auc(y, y + rng.normal(0, 0.1, 2000), rng.random(2000), bins=10) > 0.99


def test_matched_auc_needs_both_classes_in_some_bin():
    with pytest.raises(ValueError):
        matched_auc(np.array([0, 0, 1, 1]), np.arange(4.0), np.array([0.0, 0.0, 1.0, 1.0]), bins=2)


def test_shape_leak_is_high_only_when_form_gives_the_label_away():
    rng = np.random.default_rng(0)
    words = "alpha beta gamma delta epsilon zeta".split()
    text = lambda n: " ".join(rng.choice(words, n))  # noqa: E731
    leaky = [rec(i, "" if i % 2 else text(8), text(8), label=int(i % 2 == 0)) for i in range(600)]
    fair = [rec(i, text(8), text(8), label=int(i % 2 == 0)) for i in range(600)]
    assert shape_leak(leaky[:400], leaky[400:])["auc"] > 0.95
    assert shape_leak(fair[:400], fair[400:])["auc"] < 0.65

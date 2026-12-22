"""Test-only datasets: fixed subset, threshold taken from PAN-WVC-10 dev, and score combinations fitted there."""

import json

import numpy as np
import pytest

from dcc_bench import data
from dcc_bench.combine import combo_features, evaluate_combo, logit
from dcc_bench.report import build_report


def rec(i, label, after="x y", flags=()):
    return {"id": f"d:{i}", "label": label, "before": "", "after": after, "changes": [{"before": "", "after": after}], "quality_flags": list(flags), "meta": {}}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_load_split_returns_the_fixed_subset_of_a_large_test_only_set(tmp_path, monkeypatch):
    write(tmp_path / "big" / "test.jsonl", [rec(i, i % 2) for i in range(50)])
    monkeypatch.setitem(data.FIXED_SUBSET, "big", 10)
    got = data.load_split("big", "test", tmp_path)
    assert len(got) == 10 and got == data.load_split("big", "test", tmp_path)
    assert got == data.subsample(data.load_split("big", "test", tmp_path, full=True), 10)


def test_report_takes_the_threshold_of_a_test_only_set_from_its_dev_dataset(tmp_path, monkeypatch):
    dev = [rec(i, int(i >= 15)) for i in range(20)]
    test = [{**rec(i, int(i >= 15)), "id": f"n:{i}"} for i in range(20)]
    write(tmp_path / "data" / "old" / "dev.jsonl", dev)
    write(tmp_path / "data" / "new" / "test.jsonl", test)
    m = tmp_path / "res" / "scores" / "m"
    write(m / "old.dev.jsonl", [{"id": r["id"], "label": r["label"], "score": 0.6 if r["label"] else 0.2} for r in dev])
    write(m / "new.test.jsonl", [{"id": r["id"], "label": r["label"], "score": 0.5 if r["label"] else 0.1} for r in test])
    monkeypatch.setitem(data.DEV_FROM, "new", "old")
    row = build_report(tmp_path / "res", datasets=["new"], data_dir=tmp_path / "data", n_boot=10)["new"]["m"]
    assert row["status"] == "ok" and row["dev_from"] == "old"
    assert row["test"]["ap"] == 1.0
    assert row["test"]["at_dev_threshold"]["recall"] == 0.0  # 0.6 from the old dev set, applied unchanged
    assert row["test"]["oracle_f1"] == 1.0


def test_logit_is_finite_at_the_ends():
    assert np.isfinite(logit(np.array([0.0, 1.0]))).all() and logit(np.array([0.5]))[0] == 0.0


def test_combo_features_use_scores_split_answers_and_form():
    recs = [rec(1, 0), rec(2, 1)]
    rows = {"a": {"d:1": {"score": 0.5}, "d:2": {"score": 0.9}},
            "s-split": {"d:1": {"score": 0.5, "raw": {"q": {"vandalism": 0.5, "harmless": 0.5}}}, "d:2": {"score": 0.5, "raw": {"q": {"vandalism": 0.9, "harmless": 0.1}}}}}
    x = combo_features(recs, rows, ["a", "s-split"], form=False)
    assert x.shape == (2, 3)  # one column for a, one per question for the split method
    assert x[0] == pytest.approx([0, 0, 0])
    assert combo_features(recs, rows, ["a"], form=True).shape[1] > 1


def test_a_combination_is_fitted_on_dev_only_and_reported_against_a_baseline():
    rng = np.random.default_rng(0)
    y_dev, y_test = rng.integers(0, 2, 1500), rng.integers(0, 2, 1500)
    x = lambda y: np.stack([y + rng.normal(0, 1, len(y)), y + rng.normal(0, 1, len(y))], 1)  # noqa: E731
    xd, xt = x(y_dev), x(y_test)
    out = evaluate_combo(xd, y_dev, xt, y_test, baseline=xt[:, 0], n_boot=200)
    assert out["ap"] > out["baseline_ap"] and out["ap_gain_ci"][0] > 0
    assert 0 < out["f1"] <= 1 and len(out["scores"]) == 1500


def test_the_report_covers_every_set_that_has_test_scores(tmp_path):
    from dcc_bench.report import scored_datasets
    d = tmp_path / "scores" / "m"
    d.mkdir(parents=True)
    for f in ("wiki-2026-12.test.jsonl", "pan-wvc-10.dev.jsonl", "pan-wvc-10.test.jsonl"):
        (d / f).write_text("")
    assert scored_datasets(tmp_path) == ["pan-wvc-10", "wiki-2026-12"]  # known order; hellofresh and PAN-11 have no scores
    assert scored_datasets(tmp_path / "empty") == ["pan-wvc-10", "hellofresh-wiki"]  # nothing scored: the default sets

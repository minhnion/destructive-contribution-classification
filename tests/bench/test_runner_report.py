import json
import math

import pytest

from dcc_bench.methods.base import Method
from dcc_bench.metrics import metrics_at_threshold
from dcc_bench.report import build_report
from dcc_bench.runner import run


def write_split(root, dataset, split, rows):
    d = root / dataset
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{split}.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def mk(i, label, before="a b", after="a c", flags=()):
    return {"id": f"ds:{i}", "title": "T", "section": None, "before": before, "after": after,
            "changes": [{"before": before, "after": after}], "context": "", "label": label,
            "quality_flags": list(flags)}


class Counting(Method):
    name, family = "counting", "test"
    chunk_size = 3

    def __init__(self):
        self.seen = []

    def score(self, recs):
        self.seen.extend(r["id"] for r in recs)
        return [{"score": 0.9 if r["label"] else 0.1, "raw": None, "error": None} for r in recs]


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "data"
    write_split(root, "ds", "dev", [mk(i, i % 2) for i in range(7)] + [mk(99, 0, "", "", ["empty_change"])])
    write_split(root, "ds", "test", [mk(100 + i, i % 3 == 0) for i in range(5)])
    return root


def test_run_scores_text_track_and_resumes(tmp_path, data):
    m = Counting()
    out = run(m, ["ds"], ["dev", "test"], data_dir=data, results_dir=tmp_path / "res")
    assert len(m.seen) == 12  # 7 dev (empty_change dropped) + 5 test
    assert "ds:99" not in m.seen
    assert out["ds"]["dev"]["scored"] == 7
    m2 = Counting()
    run(m2, ["ds"], ["dev", "test"], data_dir=data, results_dir=tmp_path / "res")
    assert m2.seen == []  # everything already done


def test_run_limit_takes_a_fixed_subset(tmp_path, data):
    a, b = Counting(), Counting()
    run(a, ["ds"], ["dev"], data_dir=data, results_dir=tmp_path / "r1", limit=3)
    run(b, ["ds"], ["dev"], data_dir=data, results_dir=tmp_path / "r2", limit=3)
    assert len(a.seen) == 3 and sorted(a.seen) == sorted(b.seen)


class Flaky(Counting):
    name = "flaky"

    def __init__(self):
        super().__init__()
        self.calls = 0

    def score(self, recs):
        self.calls += 1
        out = super().score(recs)
        if self.calls == 1:
            out[0] = {"score": math.nan, "raw": None, "error": "boom"}
        return out


def test_failed_rows_are_retried_on_the_next_run(tmp_path, data):
    m = Flaky()
    out = run(m, ["ds"], ["dev"], data_dir=data, results_dir=tmp_path / "res")
    assert out["ds"]["dev"]["errors"] == 1
    class Steady(Counting):
        name = "flaky"  # same method, same score directory

    m2 = Steady()
    run(m2, ["ds"], ["dev"], data_dir=data, results_dir=tmp_path / "res")
    assert len(m2.seen) == 1


class Dead(Counting):
    name = "dead"

    def score(self, recs):
        raise RuntimeError("server gone")


def test_a_chunk_that_keeps_failing_aborts_the_run(tmp_path, data):
    with pytest.raises(RuntimeError, match="server gone"):
        run(Dead(), ["ds"], ["dev"], data_dir=data, results_dir=tmp_path / "res", chunk_retry_wait=0)


def test_report_takes_the_threshold_from_dev_only(tmp_path, data):
    from dcc_bench.store import ScoreStore
    res = tmp_path / "res"
    data = tmp_path / "data2"
    write_split(data, "ds", "dev", [dict(mk(0, i % 2), id=f"d{i}") for i in range(10)])
    write_split(data, "ds", "test", [dict(mk(0, i % 2), id=f"t{i}") for i in range(10)])
    st = ScoreStore(res / "scores" / "m", {"m": 1})
    # dev: positives at 0.6, negatives at 0.4 -> any threshold in (0.4, 0.6]; best-F1 picks 0.6
    st.append("ds", "dev", [{"id": f"d{i}", "label": i % 2, "score": 0.6 if i % 2 else 0.4} for i in range(10)])
    # test: shifted scores; a threshold fitted on test would be 0.3
    test_rows = [{"id": f"t{i}", "label": i % 2, "score": 0.5 if i % 2 else 0.3} for i in range(10)]
    test_rows[0]["score"] = math.nan  # one failed row: imputed, counted
    st.append("ds", "test", test_rows)
    rep = build_report(res, datasets=["ds"], data_dir=data, n_boot=50)
    row = rep["ds"]["m"]
    assert row["threshold"] == pytest.approx(0.6)
    ys = [r["label"] for r in test_rows]
    ss = [0.5 if math.isnan(r["score"]) else r["score"] for r in test_rows]
    assert row["test"]["at_dev_threshold"]["f1"] == pytest.approx(metrics_at_threshold(ys, ss, 0.6)["f1"])
    assert row["test"]["n_failed"] == 1
    assert row["test"]["ap"] == pytest.approx(row["test"]["ap"])  # finite
    assert row["test"]["ap_ci"][0] <= row["test"]["ap_ci"][1]


def test_report_marks_incomplete_methods(tmp_path, data):
    from dcc_bench.store import ScoreStore
    res = tmp_path / "res"
    st = ScoreStore(res / "scores" / "half", {"m": 1})
    st.append("ds", "dev", [{"id": "ds:0", "label": 0, "score": 0.1}])
    rep = build_report(res, datasets=["ds"], data_dir=data, n_boot=10)
    assert rep["ds"]["half"]["status"] == "incomplete"

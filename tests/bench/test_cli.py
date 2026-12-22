import json

from dcc_bench import cli
from dcc_bench.methods import METHODS
from dcc_bench.methods.base import Method


class Broken(Method):
    name, family = "test-broken", "test"

    def score(self, recs):
        raise RuntimeError("model crashed")


class Fine(Method):
    name, family = "test-fine", "test"

    def score(self, recs):
        return [{"score": 0.5, "raw": None, "error": None} for _ in recs]


def test_a_failing_method_does_not_stop_the_next_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(METHODS, "test-broken", Broken)
    monkeypatch.setitem(METHODS, "test-fine", Fine)
    monkeypatch.setattr("dcc_bench.runner.time.sleep", lambda s: None)
    status = cli.main(["score", "test-broken", "test-fine", "--limit", "3", "--results", str(tmp_path)])
    assert status == 1
    rows = (tmp_path / "scores" / "test-fine" / "pan-wvc-10.dev.jsonl").read_text().splitlines()
    assert len(rows) == 3 and json.loads(rows[0])["score"] == 0.5
    assert "model crashed" in capsys.readouterr().err

import json
import math

import pytest

from dcc_bench.readout import binary_prob_from_top, harmony_readout_prompt, split_harmony, yes_no_token_ids
from dcc_bench.store import ConfigMismatch, ScoreStore


# ---------------------------------------------------------------- readout

def test_binary_prob_from_top_renormalises_over_label_ids():
    top = {"token_id:16": math.log(0.6), "token_id:15": math.log(0.2), "token_id:99": math.log(0.2)}
    p, mass, missing = binary_prob_from_top(top, pos_ids=[16], neg_ids=[15])
    assert p == pytest.approx(0.75)
    assert mass == pytest.approx(0.8)
    assert missing == 0


def test_binary_prob_sums_several_ids_per_label():
    top = {"token_id:1": math.log(0.3), "token_id:2": math.log(0.3), "token_id:3": math.log(0.2)}
    p, _, _ = binary_prob_from_top(top, pos_ids=[1, 2], neg_ids=[3])
    assert p == pytest.approx(0.75)


def test_binary_prob_missing_label_uses_floor_below_top_k():
    top = {"token_id:1": math.log(0.9), "token_id:7": math.log(0.05)}
    p, _, missing = binary_prob_from_top(top, pos_ids=[1], neg_ids=[3])
    assert missing == 1
    assert 0.9 < p < 1.0  # the absent label gets less than the smallest listed probability


def test_binary_prob_nan_when_no_label_and_no_top():
    p, mass, missing = binary_prob_from_top({}, pos_ids=[1], neg_ids=[3])
    assert math.isnan(p) and missing == 2


class FakeTok:
    vocab = {"Yes": 1, " Yes": 2, "yes": 3, "No": 4, " no": 5, "YES": None}

    def encode(self, text, add_special_tokens=False):
        v = self.vocab.get(text)
        return [v] if v is not None else [8, 9]


def test_yes_no_token_ids_keeps_only_single_token_variants():
    pos, neg = yes_no_token_ids(FakeTok())
    assert set(pos) == {1, 2, 3} and set(neg) == {4, 5}


def test_split_harmony_reads_analysis_and_final():
    text = ("<|channel|>analysis<|message|>Looks like vandalism.<|end|><|start|>assistant"
            "<|channel|>final<|message|>1")
    analysis, final = split_harmony(text)
    assert analysis == "Looks like vandalism." and final == "1"


def test_split_harmony_truncated_generation():
    analysis, final = split_harmony("<|channel|>analysis<|message|>Thinking about it and")
    assert analysis == "Thinking about it and" and final is None


def test_harmony_readout_prompt_ends_at_final_channel():
    p = harmony_readout_prompt("PROMPT<|start|>assistant", "Some reasoning")
    assert p == ("PROMPT<|start|>assistant<|channel|>analysis<|message|>Some reasoning<|end|>"
                 "<|start|>assistant<|channel|>final<|message|>")
    assert harmony_readout_prompt("P<|start|>assistant", None) == "P<|start|>assistant<|channel|>final<|message|>"


# ---------------------------------------------------------------- store

def test_store_appends_and_resumes(tmp_path):
    st = ScoreStore(tmp_path / "m", {"model": "a", "v": 1})
    st.append("pan", "dev", [{"id": "1", "label": 0, "score": 0.2}, {"id": "2", "label": 1, "score": 0.9}])
    st2 = ScoreStore(tmp_path / "m", {"model": "a", "v": 1})
    assert st2.done_ids("pan", "dev") == {"1", "2"}
    assert st2.load("pan", "dev")["2"]["score"] == 0.9


def test_store_rejects_changed_config(tmp_path):
    ScoreStore(tmp_path / "m", {"model": "a"})
    with pytest.raises(ConfigMismatch):
        ScoreStore(tmp_path / "m", {"model": "b"})
    ScoreStore(tmp_path / "m", {"model": "b"}, fresh=True)  # fresh wipes the old scores
    assert not list((tmp_path / "m").glob("*.jsonl"))


def test_store_errors_are_retried_and_last_line_wins(tmp_path):
    st = ScoreStore(tmp_path / "m", {"x": 1})
    st.append("d", "test", [{"id": "1", "label": 1, "score": math.nan, "error": "timeout"}])
    assert st.done_ids("d", "test") == set()  # failed rows are not done
    assert st.done_ids("d", "test", include_errors=True) == {"1"}
    st.append("d", "test", [{"id": "1", "label": 1, "score": 0.7}])
    assert st.load("d", "test")["1"]["score"] == 0.7


def test_store_ignores_a_torn_last_line(tmp_path):
    st = ScoreStore(tmp_path / "m", {"x": 1})
    st.append("d", "dev", [{"id": "1", "label": 0, "score": 0.1}])
    with open(st.path("d", "dev"), "a") as fh:
        fh.write('{"id": "2", "label": 1, "sco')  # crash in the middle of a write
    assert ScoreStore(tmp_path / "m", {"x": 1}).done_ids("d", "dev") == {"1"}


def test_store_writes_nan_as_null(tmp_path):
    st = ScoreStore(tmp_path / "m", {"x": 1})
    st.append("d", "dev", [{"id": "1", "label": 0, "score": math.nan, "error": "e"}])
    line = st.path("d", "dev").read_text().strip()
    assert json.loads(line)["score"] is None
    assert math.isnan(st.load("d", "dev")["1"]["score"])

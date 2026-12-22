import pytest

from conftest import MODELS
from dcc_bench.methods.local import nli_encode


@pytest.fixture(scope="module")
def nli_tok():
    if not (MODELS / "deberta-v3-large-nli" / "tokenizer_config.json").exists():
        pytest.skip("deberta tokenizer not downloaded")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODELS / "deberta-v3-large-nli"))


def test_long_premise_and_long_hypothesis_fit_512_tokens(nli_tok):
    long = "word " * 1500  # both sides far past 512 tokens, as in a rewritten paragraph
    enc = nli_encode(nli_tok, [long, "short premise"], [long, "short hypothesis"])
    assert enc["input_ids"].shape[1] <= 512


def test_short_pair_is_not_truncated(nli_tok):
    enc = nli_encode(nli_tok, ["The cat sat."], ["A cat is sitting."])
    text = nli_tok.decode(enc["input_ids"][0], skip_special_tokens=True)
    assert "The cat sat." in text and "A cat is sitting." in text

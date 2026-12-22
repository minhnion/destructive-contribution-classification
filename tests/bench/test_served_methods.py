import pytest

from conftest import BENIGN, MODELS, VANDAL, FakeVLLM
from dcc_bench.methods import Ctx, get
from dcc_bench.readout import yes_no_token_ids


def run_method(name, fake, recs, shim=False):
    m = get(name)
    ctx = Ctx(url=fake.url, shim_url=fake.url, models=MODELS)
    m.setup(ctx)
    try:
        return m.score(recs)
    finally:
        m.close()


@pytest.fixture
def qwen_fake(qwen_tok):
    pos, neg = yes_no_token_ids(qwen_tok)
    f = FakeVLLM(qwen_tok, pos[0], neg[0])
    yield f
    f.close()


def test_qwen_judge_averages_both_answer_orders(qwen_fake):
    out = run_method("qwen3.8-27b-judge", qwen_fake, [VANDAL, BENIGN])
    assert out[0]["score"] == pytest.approx((0.9 + 0.8) / 2)
    assert out[1]["score"] == pytest.approx((0.2 + 0.1) / 2)
    assert out[0]["error"] is None
    prompts = qwen_fake.prompts()
    assert len(prompts) == 4
    assert all(p.endswith("<think>\n\n</think>\n\n") for p in prompts)  # thinking off
    assert sum("Answer Yes or No." in p for p in prompts) == 2 and sum("Answer No or Yes." in p for p in prompts) == 2
    assert all("[-2-] {+200+}" in p for p in prompts if "Paris has about" in p)


def test_qwen_think_reads_after_the_closed_thought(qwen_tok):
    pos, neg = yes_no_token_ids(qwen_tok)
    f = FakeVLLM(qwen_tok, pos[0], neg[0], gen_text="It adds an insult, vandalism.\n</think>")
    try:
        out = run_method("qwen3.8-27b-think", f, [VANDAL])
        readout = f.prompts()[-1]
        assert readout.endswith("vandalism.\n</think>\n\n")
        assert out[0]["raw"]["closed"] is True and out[0]["score"] == pytest.approx(0.9)
        gen_req = f.requests[0]
        assert gen_req["stop"] == ["</think>"] and gen_req["max_tokens"] == 1024
    finally:
        f.close()


def test_qwen_think_closes_a_thought_cut_by_the_budget(qwen_tok):
    pos, neg = yes_no_token_ids(qwen_tok)
    f = FakeVLLM(qwen_tok, pos[0], neg[0], gen_text="Let me think about this for a very long")
    try:
        out = run_method("qwen3.8-27b-think", f, [BENIGN])
        assert f.prompts()[-1].endswith("for a very long\n</think>\n\n")
        assert out[0]["raw"]["closed"] is False
    finally:
        f.close()


def test_safeguard_direct_opens_the_final_channel(gptoss_tok):
    one, zero = gptoss_tok.encode("1", add_special_tokens=False)[0], gptoss_tok.encode("0", add_special_tokens=False)[0]
    f = FakeVLLM(gptoss_tok, one, zero)
    try:
        out = run_method("gpt-oss-safeguard-20b-direct", f, [VANDAL, BENIGN])
        assert out[0]["score"] == pytest.approx(0.9) and out[1]["score"] == pytest.approx(0.2)
        p = f.prompts()[0]
        assert p.endswith("<|start|>assistant<|channel|>final<|message|>")
        assert "Current date: 2026-12-21" in p and "Reasoning: low" in p
        assert "# Destructive edits to an encyclopedia article" in p  # policy in the developer message
    finally:
        f.close()


def test_safeguard_reason_reads_after_its_own_analysis(gptoss_tok):
    one, zero = gptoss_tok.encode("1", add_special_tokens=False)[0], gptoss_tok.encode("0", add_special_tokens=False)[0]
    gen = "<|channel|>analysis<|message|>Inserted LOL and a false number.<|end|><|start|>assistant<|channel|>final<|message|>1"
    f = FakeVLLM(gptoss_tok, one, zero, gen_text=gen)
    try:
        out = run_method("gpt-oss-safeguard-20b-reason", f, [VANDAL])
        readout = f.prompts()[-1]
        assert readout.endswith("<|channel|>analysis<|message|>Inserted LOL and a false number.<|end|>"
                                "<|start|>assistant<|channel|>final<|message|>")
        assert out[0]["raw"]["hard"] == 1 and out[0]["score"] == pytest.approx(0.9)
        assert f.requests[0]["skip_special_tokens"] is False
    finally:
        f.close()


def test_server_errors_are_retried(qwen_tok):
    pos, neg = yes_no_token_ids(qwen_tok)
    f = FakeVLLM(qwen_tok, pos[0], neg[0], fail_first=2)
    try:
        out = run_method("qwen3.8-27b-judge", f, [VANDAL])
        assert out[0]["error"] is None and out[0]["score"] == pytest.approx(0.85)
    finally:
        f.close()


def test_a_rejected_record_fails_alone(qwen_tok):
    pos, neg = yes_no_token_ids(qwen_tok)
    f = FakeVLLM(qwen_tok, pos[0], neg[0])
    bad = dict(BENIGN, id="t:3", after="TOO LONG", changes=[{"before": BENIGN["before"], "after": "TOO LONG"}])
    try:
        out = run_method("qwen3.8-27b-judge", f, [VANDAL, bad])
        assert out[0]["error"] is None
        assert "HTTP 400" in out[1]["error"]
    finally:
        f.close()


def test_anyjev_l0_ranks_vandalism_above_typo_fix(qwen_fake):
    out = run_method("anyjev-l0-qwen3.8-27b", qwen_fake, [VANDAL, BENIGN])
    assert out[0]["score"] > out[1]["score"]
    prompts = qwen_fake.prompts()
    assert any("Answer Yes or No." in p for p in prompts) and any("Answer No or Yes." in p for p in prompts)


def test_openjev_posts_the_decision_request_to_the_shim(qwen_tok):
    f = FakeVLLM(qwen_tok, 0, 1)
    try:
        out = run_method("openjev-fp8", f, [VANDAL, BENIGN])
        assert [o["score"] for o in out] == [0.95, 0.05]
        req = f.requests[0]
        assert req["questions"]["destructive"]["type"] == "noul" and "Article: Paris" in req["state"]
    finally:
        f.close()


# ---- one question per type of damage

def test_split_questions_cover_every_type_of_damage_and_an_overall_check():
    from dcc_bench.prompts import SPLIT_QUESTIONS
    assert set(SPLIT_QUESTIONS) == {"vandalism", "false_claim", "promotion", "removal", "harmless"}


def test_qwen_split_asks_each_question_once_and_keeps_every_answer(qwen_fake):
    from dcc_bench.prompts import SPLIT_QUESTIONS
    out = run_method("qwen3.8-27b-split", qwen_fake, [VANDAL])
    prompts = qwen_fake.prompts()
    assert len(prompts) == len(SPLIT_QUESTIONS)
    assert all(sum(q in p for p in prompts) == 1 for q in SPLIT_QUESTIONS.values())
    assert out[0]["raw"]["q"] == pytest.approx({k: 0.9 for k in SPLIT_QUESTIONS})
    assert out[0]["score"] == pytest.approx(0.9)  # untrained score: the strongest damage question


def test_split_score_ignores_the_harmless_question():
    from dcc_bench.methods.served import split_score
    assert split_score({"vandalism": 0.1, "false_claim": 0.3, "promotion": 0.2, "removal": 0.0, "harmless": 0.9}) == 0.3


def test_tdecision_split_request_sends_all_questions_together():
    from dcc_bench.prompts import SPLIT_QUESTIONS, split_request
    req = split_request(VANDAL)
    assert {k: q["instructions"] for k, q in req["questions"].items()} == SPLIT_QUESTIONS
    assert all(q["type"] == "noul" for q in req["questions"].values())

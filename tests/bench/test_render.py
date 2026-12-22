from dcc_bench.render import (
    added_text,
    removed_text,
    render_state,
    truncate_middle,
    word_diff_summary,
)


def rec(before, after, title="Paris", section=None, context="", changes=None):
    if changes is None:
        changes = [{"before": before, "after": after}]
    return {"id": "x:1", "title": title, "section": section, "before": before, "after": after,
            "changes": changes, "context": context, "label": 0}


def test_word_diff_marks_replaced_number():
    s = word_diff_summary([{"before": "Paris has about 2 million inhabitants.",
                            "after": "Paris has about 200 million inhabitants."}])
    assert "[-2-]" in s and "{+200+}" in s
    assert "million" in s  # context around the change is kept


def test_word_diff_drops_far_context():
    words = " ".join(f"w{i}" for i in range(100))
    s = word_diff_summary([{"before": words, "after": words.replace("w50", "XX")}], context_words=3)
    assert "w47" in s and "w53" in s
    assert "w10" not in s and "w90" not in s


def test_word_diff_joins_hunks_with_ellipsis():
    s = word_diff_summary([{"before": "a b c", "after": "a X c"}, {"before": "d e f", "after": "d e f g"}])
    assert "[-b-]" in s and "{+g+}" in s and " … " in s


def test_added_and_removed_text_are_word_level():
    ch = [{"before": "The cat sat on the mat.", "after": "The dog sat on the mat. LOL"}]
    assert added_text(ch) == "dog LOL"
    assert removed_text(ch) == "cat"


def test_added_text_for_pure_addition_and_deletion():
    assert added_text([{"before": "", "after": "new line"}]) == "new line"
    assert removed_text([{"before": "old line", "after": ""}]) == "old line"
    assert added_text([{"before": "old line", "after": ""}]) == ""


def test_truncate_middle_keeps_head_and_tail():
    text = "A" * 100 + "B" * 100
    out = truncate_middle(text, 50)
    assert len(out) <= 50 + len(" […] ")
    assert out.startswith("A") and out.endswith("B") and "[…]" in out
    assert truncate_middle("short", 50) == "short"


def test_render_state_has_title_section_before_after():
    s = render_state(rec("Paris has 2 million people.", "Paris has 200 million people.", section="Demographics"))
    assert "Article: Paris" in s
    assert "Section: Demographics" in s
    assert "Text before the edit:\nParis has 2 million people." in s
    assert "Text after the edit:\nParis has 200 million people." in s
    assert "[-2-]" in s


def test_render_state_lead_section_and_empty_sides():
    s = render_state(rec("", "Some new text."))
    assert "Section: (lead section)" in s
    assert "Text before the edit:\n(nothing: the text was added)" in s
    # a pure addition needs no word diff: it would repeat the after text
    assert "Word-level diff" not in s


def test_render_state_includes_context_when_present():
    s = render_state(rec("x", "y", context="line above\nline below"))
    assert "Unchanged text around the edit:\nline above\nline below" in s


def test_render_state_bounds_length():
    big = "word " * 20000
    s = render_state(rec(big, big + " vandal"))
    assert len(s) < 9000


def test_render_state_is_deterministic():
    r = rec("a b c", "a X c", context="ctx")
    assert render_state(r) == render_state(dict(r))

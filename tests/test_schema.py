import pytest

from dcc_data.schema import SchemaError, build_record, validate_record


def make(**over):
    kwargs = dict(
        source="toy",
        edit_id="42",
        title="Paris",
        section="History",
        changes=[("old a", "new a"), ("", "added b"), ("removed c", "")],
        context="",
        label=1,
        label_raw="vandalism",
        label_source="human_majority",
        label_confidence=0.75,
        timestamp="2010-01-01T00:00:00Z",
        split="train",
        meta={"old_revid": 1, "new_revid": 2},
    )
    kwargs.update(over)
    return build_record(**kwargs)


def test_id_combines_source_and_edit_id():
    assert make()["id"] == "toy:42"


def test_before_and_after_are_joined_from_non_empty_change_sides():
    rec = make()
    assert rec["before"] == "old a\nremoved c"
    assert rec["after"] == "new a\nadded b"


def test_changes_are_stored_as_aligned_dicts():
    assert make()["changes"] == [
        {"before": "old a", "after": "new a"},
        {"before": "", "after": "added b"},
        {"before": "removed c", "after": ""},
    ]


def test_change_pairs_with_both_sides_empty_are_dropped():
    assert make(changes=[("", ""), ("a", "b")])["changes"] == [{"before": "a", "after": "b"}]


def test_whitespace_or_case_or_punctuation_only_edit_is_flagged_trivial():
    rec = make(changes=[("Paris is big.", "paris  is big")])
    assert "trivial_change" in rec["quality_flags"]


def test_real_word_change_is_not_flagged_trivial():
    rec = make(changes=[("Paris is big.", "Paris is small.")])
    assert "trivial_change" not in rec["quality_flags"]


def test_no_textual_change_is_flagged_empty():
    rec = make(changes=[], extra_flags=["markup_only"])
    assert rec["quality_flags"] == ["empty_change", "markup_only"]


def test_lengths_are_reported():
    rec = make(changes=[("abc", "abcdef")])
    assert (rec["n_chars_before"], rec["n_chars_after"]) == (3, 6)


def test_built_record_passes_validation():
    validate_record(make())


@pytest.mark.parametrize(
    "field,value",
    [
        ("label", 2),
        ("label", True),
        ("label_confidence", 1.5),
        ("split", "val"),
        ("before", None),
        ("label_source", "guess"),
    ],
)
def test_validation_rejects_invalid_values(field, value):
    rec = make()
    rec[field] = value
    with pytest.raises(SchemaError):
        validate_record(rec)


def test_validation_rejects_missing_field():
    rec = make()
    del rec["changes"]
    with pytest.raises(SchemaError):
        validate_record(rec)


def test_validation_rejects_before_inconsistent_with_changes():
    rec = make()
    rec["before"] = "tampered"
    with pytest.raises(SchemaError):
        validate_record(rec)

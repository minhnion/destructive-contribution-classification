from collections import Counter

import pytest

from dcc_data.splits import assign_split


def test_same_group_key_always_gets_same_split():
    assert {assign_split("Paris", salt="s") for _ in range(5)} == {assign_split("Paris", salt="s")}


def test_split_proportions_follow_ratios():
    n = 20000
    counts = Counter(assign_split(f"title-{i}", salt="s", ratios=(0.8, 0.1, 0.1)) for i in range(n))
    assert abs(counts["train"] / n - 0.8) < 0.02
    assert abs(counts["dev"] / n - 0.1) < 0.02
    assert abs(counts["test"] / n - 0.1) < 0.02


def test_zero_ratio_split_is_never_assigned():
    assert {assign_split(f"k{i}", salt="s", ratios=(0.9, 0.1, 0.0)) for i in range(2000)} == {"train", "dev"}


def test_salt_changes_assignment():
    keys = [f"k{i}" for i in range(200)]
    assert [assign_split(k, salt="a") for k in keys] != [assign_split(k, salt="b") for k in keys]


def test_ratios_must_sum_to_one():
    with pytest.raises(ValueError):
        assign_split("x", salt="s", ratios=(0.8, 0.1, 0.2))

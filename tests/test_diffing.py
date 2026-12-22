from dcc_data.diffing import line_hunks


def pairs(hunks):
    return [(h.old, h.new) for h in hunks]


def test_identical_texts_have_no_hunks():
    assert line_hunks(["a", "b"], ["a", "b"]) == []


def test_pure_insertion_has_empty_old_side_and_insertion_point():
    hunks = line_hunks(["a", "c"], ["a", "b", "c"])
    assert pairs(hunks) == [([], ["b"])]
    assert hunks[0].old_start == 1
    assert hunks[0].new_start == 1


def test_pure_deletion_has_empty_new_side():
    hunks = line_hunks(["a", "b", "c"], ["a", "c"])
    assert pairs(hunks) == [(["b"], [])]
    assert hunks[0].old_start == 1


def test_separate_changes_become_separate_hunks_in_document_order():
    old = ["intro", "x = 1", "middle", "y = 2", "end"]
    new = ["intro", "x = 100", "middle", "end", "appended"]
    assert pairs(line_hunks(old, new)) == [
        (["x = 1"], ["x = 100"]),
        (["y = 2"], []),
        ([], ["appended"]),
    ]


def test_blanking_whole_page_is_one_hunk():
    assert pairs(line_hunks(["p1", "p2", "p3"], [])) == [(["p1", "p2", "p3"], [])]


def test_repeated_lines_are_not_treated_as_junk():
    # difflib's autojunk heuristic would ignore lines that repeat often in long texts;
    # a vandal duplicating a common line must still show up as an insertion.
    old = ["x"] * 300 + ["tail"]
    new = ["x"] * 300 + ["x", "tail"]
    hunks = line_hunks(old, new)
    assert sum(len(h.new) for h in hunks) - sum(len(h.old) for h in hunks) == 1
